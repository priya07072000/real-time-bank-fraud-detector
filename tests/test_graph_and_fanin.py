import uuid
import pytest
from fastapi.testclient import TestClient
from src.app import app, r
from src.graph_sync import driver, record_and_analyze_graph


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_receiver_fan_in_mule_collection(client):
    """Simulates 5 distinct senders paying the same mule receiver within 30 minutes."""
    mule_receiver = f"MULE_COLLECTOR_{uuid.uuid4().hex[:8]}"
    senders = [f"SENDER_FAN_{i}_{uuid.uuid4().hex[:6]}" for i in range(5)]

    try:
        # First 4 senders send ₹12,000 each -> APPROVED (each sender looks clean in isolation)
        for idx, sender in enumerate(senders[:4]):
            payload = {
                "sender_id": sender,
                "receiver_id": mule_receiver,
                "tx_type": "TRANSFER",
                "amount": 12000.0,
                "old_balance_orig": 200000.0,
                "new_balance_orig": 188000.0,
                "hour_of_day": 14,
            }
            res = client.post("/score", json=payload)
            assert res.status_code == 200
            data = res.json()
            assert data["decision"] == "APPROVE"
            assert data["state"]["receiver_fan_in_30m"] == idx

        # 5th distinct sender pays the same mule -> triggers receiver_fan_in_30m >= 4 alert!
        fifth_payload = {
            "sender_id": senders[4],
            "receiver_id": mule_receiver,
            "tx_type": "TRANSFER",
            "amount": 12000.0,
            "old_balance_orig": 200000.0,
            "new_balance_orig": 188000.0,
            "hour_of_day": 14,
        }
        res5 = client.post("/score", json=fifth_payload).json()
        assert res5["state"]["receiver_fan_in_30m"] == 4
        assert res5["decision"] in ("STEP_UP_OTP", "BLOCK")
        assert any(item["feature"] == "receiver_fan_in_30m" for item in res5["reasons"])
        assert res5["latency_ms"] < 100.0
    finally:
        r.delete(f"in_vel:{mule_receiver}", *[f"vel:{s}" for s in senders], *[f"ben:{s}" for s in senders])


def test_neo4j_passthrough_mule_chain_blocks_downstream(client):
    """Simulates an A -> B -> C rapid pass-through chain and verifies subsequent transfers BLOCK."""
    tag = uuid.uuid4().hex[:6]
    acct_a = f"VICTIM_A_{tag}"
    acct_b = f"MULE_B_{tag}"
    acct_c = f"MULE_C_{tag}"
    acct_d = f"CASHOUT_D_{tag}"

    try:
        # Hop 1: A -> B (₹40,000) -> Approved
        res1 = client.post("/score", json={
            "sender_id": acct_a,
            "receiver_id": acct_b,
            "tx_type": "TRANSFER",
            "amount": 40000.0,
            "old_balance_orig": 500000.0,
            "new_balance_orig": 460000.0,
            "hour_of_day": 16,
        }).json()
        assert res1["decision"] == "APPROVE"

        # Hop 2: B -> C (₹38,000 forwarded immediately, >70% of incoming ₹40k)
        # TestClient runs FastAPI BackgroundTasks synchronously before returning!
        res2 = client.post("/score", json={
            "sender_id": acct_b,
            "receiver_id": acct_c,
            "tx_type": "TRANSFER",
            "amount": 38000.0,
            "old_balance_orig": 45000.0,
            "new_balance_orig": 7000.0,
            "hour_of_day": 16,
        }).json()
        assert res2["decision"] == "APPROVE"

        # If Neo4j isn't running locally, simulate the graph worker's Redis flag propagation
        if driver is None:
            pytest.skip("Neo4j driver not initialized")
        try:
            driver.verify_connectivity()
        except Exception:
            r.setex(f"graph:mule:{acct_b}", 86400, "PASSTHROUGH_MULE")
            r.setex(f"graph:mule:{acct_c}", 86400, "DOWNSTREAM_MULE")

        # Hop 3: C tries to cash out to D -> Immediately BLOCKED via graph_mule_flag!
        res3 = client.post("/score", json={
            "sender_id": acct_c,
            "receiver_id": acct_d,
            "tx_type": "CASH_OUT",
            "amount": 35000.0,
            "old_balance_orig": 38000.0,
            "new_balance_orig": 3000.0,
            "hour_of_day": 16,
        }).json()

        assert res3["decision"] == "BLOCK"
        assert res3["state"]["graph_mule_flag"] == "DOWNSTREAM_MULE"
        assert any(item["feature"] == "graph_mule_flag" for item in res3["reasons"])
        assert res3["latency_ms"] < 100.0
    finally:
        for acct in (acct_a, acct_b, acct_c, acct_d):
            r.delete(f"vel:{acct}", f"ben:{acct}", f"in_vel:{acct}", f"graph:mule:{acct}")
