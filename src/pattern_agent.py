import json
import statistics
import urllib.request
from collections import Counter
import redis
from neo4j import GraphDatabase
import os

r = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
    decode_responses=True,
    socket_timeout=0.5,
)
driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "fraudgraph123")),
)

def hunt_hidden_graph_clusters() -> dict:
    """Queries Neo4j for multi-account IP/Device hubs, pass-through chains, and circular wash loops."""
    findings = {"shared_ip_hubs": [], "shared_device_hubs": [], "circular_wash_loops": []}
    try:
        with driver.session() as session:
            # 1. Shared IP hubs (>= 2 accounts on same IP)
            ip_rows = session.run("""
                MATCH (a:Account)-[:FROM_IP]->(ip:IP)
                WITH ip.addr AS ip_addr, collect(DISTINCT a.id) AS accounts
                WHERE size(accounts) >= 2
                RETURN ip_addr, accounts, size(accounts) AS acct_count
                ORDER BY acct_count DESC LIMIT 5
            """)
            findings["shared_ip_hubs"] = [dict(row) for row in ip_rows]

            # 2. Shared Device hubs (>= 2 accounts on same phone)
            dev_rows = session.run("""
                MATCH (a:Account)-[:USED_DEVICE]->(d:Device)
                WITH d.id AS device_id, collect(DISTINCT a.id) AS accounts
                WHERE size(accounts) >= 2
                RETURN device_id, accounts, size(accounts) AS acct_count
                ORDER BY acct_count DESC LIMIT 5
            """)
            findings["shared_device_hubs"] = [dict(row) for row in dev_rows]

            # 3. Circular wash transfers (A -> B -> C -> A)
            loop_rows = session.run("""
                MATCH path = (a:Account)-[:SENT*3..4]->(a)
                RETURN [n IN nodes(path) | n.id] AS ring_path
                LIMIT 5
            """)
            findings["circular_wash_loops"] = [row["ring_path"] for row in loop_rows]
    except Exception as exc:
        findings["error"] = f"Neo4j unavailable: {exc}"
    return findings

def mine_redis_evaluation_patterns() -> dict:
    """Scans Redis audit logs for missed frauds (False Negatives) and noisy reason codes."""
    missed_frauds = []
    false_positives = []

    for key in r.scan_iter(match="eval:tx:*", count=500):
        raw = r.get(key)
        if not raw:
            continue
        rec = json.loads(raw)
        if rec.get("actual_fraud") is True and rec.get("decision") == "APPROVE":
            missed_frauds.append(rec)
        elif rec.get("actual_fraud") is False and rec.get("decision") in ("BLOCK", "STEP_UP_OTP"):
            false_positives.append(rec)

    missed_amounts = [m["amount"] for m in missed_frauds]
    near_threshold_count = sum(1 for a in missed_amounts if 40000.0 <= a < 50000.0)

    # Audit per-feature precision for noisy rules
    noisy_features = []
    for key in r.scan_iter(match="eval:reason:*", count=100):
        feat = key.split("eval:reason:")[1]
        stats = r.hgetall(key)
        hits = int(stats.get("true_hits", 0))
        alarms = int(stats.get("false_alarms", 0))
        total = hits + alarms
        if total >= 3 and (hits / total) < 0.70:
            noisy_features.append({
                "feature": feat,
                "precision": round(hits / total, 3),
                "false_alarms": alarms,
            })

    return {
        "missed_fraud_count": len(missed_frauds),
        "missed_median_amount": round(statistics.median(missed_amounts), 2) if missed_amounts else 0.0,
        "structuring_under_50k_count": near_threshold_count,
        "false_positive_count": len(false_positives),
        "noisy_fp_features": Counter(
            f for fp in false_positives for f in fp.get("top_features", [])
        ).most_common(3),
        "low_precision_rules": noisy_features,
    }

def generate_candidate_rules(graph_findings: dict, eval_findings: dict) -> list:
    """Synthesizes actionable guardrail proposals from discovered graph & evaluation anomalies."""
    proposals = []

    for hub in graph_findings.get("shared_ip_hubs", []):
        if hub["acct_count"] >= 3:
            proposals.append({
                "rule_id": f"BLOCK_IP_HUB_{hub['ip_addr']}",
                "trigger": f"ip_address == '{hub['ip_addr']}'",
                "action": "BLOCK",
                "evidence": f"{hub['acct_count']} distinct accounts ({hub['accounts']}) linked to IP",
            })

    if graph_findings.get("circular_wash_loops"):
        proposals.append({
            "rule_id": "BLOCK_CIRCULAR_WASH_LOOP",
            "trigger": "Account participates in 3-4 hop closed transfer cycle (A -> B -> C -> A)",
            "action": "BLOCK",
            "evidence": f"Detected cycles: {graph_findings['circular_wash_loops']}",
        })

    if eval_findings.get("structuring_under_50k_count", 0) >= 2:
        proposals.append({
            "rule_id": "LOWER_NEW_RECEIVER_THRESHOLD",
            "trigger": "is_new_receiver == 1 AND amount >= 40000",
            "action": "STEP_UP_OTP",
            "evidence": f"{eval_findings['structuring_under_50k_count']} missed frauds structured between ₹40k–₹49.9k",
        })

    for rule in eval_findings.get("low_precision_rules", []):
        proposals.append({
            "rule_id": f"TUNE_NOISY_FEATURE_{rule['feature'].upper()}",
            "trigger": f"Raise threshold or add secondary condition on '{rule['feature']}'",
            "action": "SHADOW_TEST",
            "evidence": f"Feature precision dropped to {rule['precision']} ({rule['false_alarms']} false alarms)",
        })

    return proposals


def summarize_with_local_llm(report_payload: dict, model: str = "llama3.2") -> str:
    """Calls local open-source Ollama LLM if running; falls back gracefully if offline."""
    ollama_host = os.getenv("OLLAMA_HOST", "localhost")
    ollama_port = os.getenv("OLLAMA_PORT", "11434")
    ollama_url = f"http://{ollama_host}:{ollama_port}/api/generate"

    prompt = (
        "You are a senior bank fraud threat-hunting analyst. Analyze these Neo4j graph findings "
        "and Redis evaluation logs, and write a concise 4-bullet executive intelligence brief "
        "explaining the active attack patterns and recommended shadow rules:\n\n"
        f"{json.dumps(report_payload, indent=2)}"
    )
    req = urllib.request.Request(
        ollama_url,
        data=json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return json.loads(resp.read().decode("utf-8")).get("response", "").strip()
    except Exception as exc:
        return (
            f"Local Ollama LLM not detected at {ollama_url} ({exc}) — "
            "generated deterministic rule proposals above."
        )

    
def enforce_proposed_guardrails(graph_findings: dict) -> list:
    """Pushes discovered high-risk IP hubs into Redis blocklist:ip with a 24h TTL."""
    enforced_ips = []
    pipe = r.pipeline()
    for hub in graph_findings.get("shared_ip_hubs", []):
        if hub["acct_count"] >= 3:
            ip_addr = hub["ip_addr"]
            pipe.sadd("blocklist:ip", ip_addr)
            pipe.expire("blocklist:ip", 86400)
            enforced_ips.append(ip_addr)
    if enforced_ips:
        pipe.execute()
    return enforced_ips


def run_threat_hunt():
    graph_findings = hunt_hidden_graph_clusters()
    eval_findings = mine_redis_evaluation_patterns()
    candidate_rules = generate_candidate_rules(graph_findings, eval_findings)
    enforced_ips = enforce_proposed_guardrails(graph_findings)

    report = {
        "graph_anomalies": graph_findings,
        "evaluation_drift": eval_findings,
        "proposed_guardrails": candidate_rules,
        "enforced_redis_ip_blocklist": enforced_ips,
    }
    brief = summarize_with_local_llm(report)

    print("\n=== THREAT-HUNTING AGENT REPORT ===")
    print(json.dumps(report, indent=2))
    print("\n=== ANALYST BRIEF ===")
    print(brief)


if __name__ == "__main__":
    run_threat_hunt()
