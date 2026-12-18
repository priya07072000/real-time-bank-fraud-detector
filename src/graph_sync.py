import logging
from typing import Optional
import redis
from neo4j import GraphDatabase
import os

logger = logging.getLogger("graph_sync")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_AUTH = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "fraudgraph123"))

r = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
    decode_responses=True,
    socket_timeout=0.05,
)

try:
    driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
except Exception as exc:
    driver = None
    logger.warning("Neo4j driver init failed (graph sync disabled): %s", exc)

def record_and_analyze_graph(
    tx_id: str,
    sender_id: str,
    receiver_id: str,
    amount: float,
    ts: float,
    device_id: Optional[str] = None,
    ip_address: Optional[str] = None,
):
    """Writes transfer, device, and IP edges to Neo4j and flags mule/device/IP rings in Redis."""
    if driver is None:
        return

    query = """
    MERGE (s:Account {id: $sender_id})
    MERGE (r:Account {id: $receiver_id})
    CREATE (s)-[:SENT {tx_id: $tx_id, amount: $amount, ts: $ts}]->(r)

    FOREACH (_ IN CASE WHEN $device_id IS NOT NULL THEN [1] ELSE [] END |
        MERGE (d:Device {id: $device_id})
        MERGE (s)-[ud:USED_DEVICE]->(d)
        SET ud.last_seen = $ts
    )

    FOREACH (_ IN CASE WHEN $ip_address IS NOT NULL THEN [1] ELSE [] END |
        MERGE (ip:IP {addr: $ip_address})
        MERGE (s)-[fi:FROM_IP]->(ip)
        SET fi.last_seen = $ts
    )

    WITH s, r
    OPTIONAL MATCH (origin:Account)-[in_tx:SENT]->(s)
    WHERE in_tx.ts >= $ts - 600 AND in_tx.amount >= $amount * 0.7
    WITH s, r, count(DISTINCT origin) AS passthrough_hops

    OPTIONAL MATCH (ring_acct:Account)-[:USED_DEVICE]->(d:Device {id: $device_id})
    WITH passthrough_hops, collect(DISTINCT ring_acct.id) AS device_accounts

    OPTIONAL MATCH (ip_acct:Account)-[:FROM_IP]->(ip:IP {addr: $ip_address})
    RETURN passthrough_hops,
           device_accounts,
           collect(DISTINCT ip_acct.id) AS ip_accounts
    """
    try:
        with driver.session() as session:
            result = session.run(
                query,
                tx_id=tx_id,
                sender_id=sender_id,
                receiver_id=receiver_id,
                amount=amount,
                ts=ts,
                device_id=device_id,
                ip_address=ip_address,
            ).single()

            if not result:
                return

            pipe = r.pipeline()
            flagged = False

            if result["passthrough_hops"] > 0:
                pipe.setex(f"graph:mule:{sender_id}", 86400, "PASSTHROUGH_MULE")
                pipe.setex(f"graph:mule:{receiver_id}", 86400, "DOWNSTREAM_MULE")
                flagged = True

            device_accounts = result["device_accounts"] or []
            if len(device_accounts) >= 3:
                for acct in device_accounts:
                    pipe.setex(f"graph:mule:{acct}", 86400, "SHARED_DEVICE_RING")
                flagged = True

            ip_accounts = result["ip_accounts"] or []
            if len(ip_accounts) >= 3:
                for acct in ip_accounts:
                    pipe.setex(f"graph:mule:{acct}", 86400, "SHARED_IP_RING")
                flagged = True

            if flagged:
                pipe.execute()
                logger.info("Graph risk propagated to Redis for %s (ip=%s)", sender_id, ip_address)
    except Exception as exc:
        logger.warning("Neo4j background sync skipped: %s", exc)
