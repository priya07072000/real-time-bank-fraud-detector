import time
import uuid
import pytest
from fastapi.testclient import TestClient
from src.app import app, r
from unittest.mock import patch
import redis

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

@pytest.fixture
def unique_sender():
    sender = f"TEST_SENDER_{uuid.uuid4().hex[:8]}"
    yield sender
    r.delete(f"vel:{sender}", f"ben:{sender}")

def test_approve_normal_transfer(client, unique_sender):
    payload = {
        "sender_id": unique_sender,
        "receiver_id": "BEN_NORMAL_01",
        "tx_type": "TRANSFER",
        "amount": 500.0,
        "old_balance_orig": 50000.0,
        "new_balance_orig": 49500.0,
        "hour_of_day": 14
    }
    res = client.post("/score", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["decision"] == "APPROVE"
    assert data["risk_score"] < 0.30
    assert data["reasons"] == []
    assert data["state"]["is_new_receiver"] is True
    assert data["state"]["tx_count_10m"] == 0
    assert data["state"]["tx_count_1h"] == 0
    assert data["latency_ms"] < 100.0

def test_block_account_drain_with_shap_reasons(client, unique_sender):
    payload = {
        "sender_id": unique_sender,
        "receiver_id": "MULE_DRAIN_99",
        "tx_type": "CASH_OUT",
        "amount": 180000.0,
        "old_balance_orig": 180000.0,
        "new_balance_orig": 0.0,
        "hour_of_day": 3
    }
    res = client.post("/score", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["decision"] == "BLOCK"
    assert data["risk_score"] >= 0.75
    assert len(data["reasons"]) > 0
    assert data["latency_ms"] < 100.0

def test_five_transfer_10min_velocity_burst(client, unique_sender):
    # Pre-register beneficiary so Rule 3 (new receiver >= 50k) doesn't interfere
    receiver = "BEN_KNOWN_01"
    r.sadd(f"ben:{unique_sender}", receiver)

    # Transfers 1 to 4: ₹10,000 each -> should all APPROVE
    for i in range(4):
        payload = {
            "sender_id": unique_sender,
            "receiver_id": receiver,
            "tx_type": "TRANSFER",
            "amount": 10000.0,
            "old_balance_orig": 500000.0 - (i * 10000.0),
            "new_balance_orig": 490000.0 - (i * 10000.0),
            "hour_of_day": 12
        }
        data = client.post("/score", json=payload).json()
        assert data["decision"] == "APPROVE"
        assert data["state"]["tx_count_10m"] == i

    # 5th transfer within 10 minutes -> triggers tx_count_10m >= 4 guardrail
    fifth_payload = {
        "sender_id": unique_sender,
        "receiver_id": receiver,
        "tx_type": "TRANSFER",
        "amount": 10000.0,
        "old_balance_orig": 460000.0,
        "new_balance_orig": 450000.0,
        "hour_of_day": 12
    }
    res5 = client.post("/score", json=fifth_payload).json()
    assert res5["decision"] in ("STEP_UP_OTP", "BLOCK")
    assert res5["state"]["tx_count_10m"] == 4
    assert any(item["feature"] == "tx_count_10m" for item in res5["reasons"])

def test_two_lakh_1hour_cumulative_drain(client, unique_sender):
    receiver = "BEN_KNOWN_02"
    r.sadd(f"ben:{unique_sender}", receiver)

    # Simulate an earlier ₹1,20,000 transfer 25 minutes ago (outside 10m, inside 1h)
    ts_25m_ago = time.time() - (25 * 60)
    r.zadd(f"vel:{unique_sender}", {f"past01:120000.0": ts_25m_ago})

    # New ₹90,000 transfer pushes 1h spend to ₹2,10,000 (>= ₹2,00,000 threshold)
    payload = {
        "sender_id": unique_sender,
        "receiver_id": receiver,
        "tx_type": "TRANSFER",
        "amount": 90000.0,
        "old_balance_orig": 800000.0,
        "new_balance_orig": 710000.0,
        "hour_of_day": 15
    }
    data = client.post("/score", json=payload).json()

    assert data["state"]["tx_count_10m"] == 0
    assert data["state"]["tx_count_1h"] == 1
    assert data["state"]["spend_sum_1h"] == 120000.0
    assert data["decision"] in ("STEP_UP_OTP", "BLOCK")
    assert any(item["feature"] == "spend_sum_1h" for item in data["reasons"])

def test_new_to_known_beneficiary_transition(client, unique_sender):
    receiver = "BEN_NEW_TO_KNOWN"

    # 1st transfer: ₹60,000 to a brand-new receiver -> triggers STEP_UP_OTP (Rule 3)
    payload1 = {
        "sender_id": unique_sender,
        "receiver_id": receiver,
        "tx_type": "TRANSFER",
        "amount": 60000.0,
        "old_balance_orig": 900000.0,
        "new_balance_orig": 840000.0,
        "hour_of_day": 11
    }
    res1 = client.post("/score", json=payload1).json()
    assert res1["state"]["is_new_receiver"] is True
    assert res1["decision"] == "STEP_UP_OTP"
    assert any(item["feature"] == "is_new_receiver" for item in res1["reasons"])

    # 2nd transfer: ₹60,000 to the NOW-KNOWN receiver -> APPROVED cleanly
    payload2 = {
        "sender_id": unique_sender,
        "receiver_id": receiver,
        "tx_type": "TRANSFER",
        "amount": 60000.0,
        "old_balance_orig": 840000.0,
        "new_balance_orig": 780000.0,
        "hour_of_day": 11
    }
    res2 = client.post("/score", json=payload2).json()
    assert res2["state"]["is_new_receiver"] is False
    assert res2["state"]["tx_count_10m"] == 1
    assert res2["decision"] == "APPROVE"

def test_blocked_tx_does_not_increment_velocity(client, unique_sender):
    fraud_payload = {
        "sender_id": unique_sender,
        "receiver_id": "MULE_01",
        "tx_type": "TRANSFER",
        "amount": 95000.0,
        "old_balance_orig": 95000.0,
        "new_balance_orig": 0.0,
        "hour_of_day": 2
    }
    res1 = client.post("/score", json=fraud_payload).json()
    assert res1["decision"] == "BLOCK"
    assert res1["state"]["tx_count_1h"] == 0

    res2 = client.post("/score", json=fraud_payload).json()
    assert res2["state"]["tx_count_1h"] == 0

@pytest.mark.parametrize("bad_payload", [
    {"sender_id": "U1", "receiver_id": "U2", "tx_type": "TRANSFER",
     "old_balance_orig": 1000.0, "new_balance_orig": 500.0, "hour_of_day": 10},
    {"sender_id": "U1", "receiver_id": "U2", "tx_type": "TRANSFER",
     "amount": "invalid_number", "old_balance_orig": 1000.0, "new_balance_orig": 500.0, "hour_of_day": 10},
    {},
    {"sender_id": "U1", "receiver_id": "U2", "tx_type": "TRANSFER",
     "amount": 0.0, "old_balance_orig": 1000.0, "new_balance_orig": 1000.0, "hour_of_day": 10},
    {"sender_id": "U1", "receiver_id": "U2", "tx_type": "TRANSFER",
     "amount": -250.0, "old_balance_orig": 1000.0, "new_balance_orig": 1250.0, "hour_of_day": 10},
    {"sender_id": "U1", "receiver_id": "U2", "tx_type": "TRANSFER",
     "amount": 100.0, "old_balance_orig": -1.0, "new_balance_orig": 0.0, "hour_of_day": 10},
    {"sender_id": "U1", "receiver_id": "U2", "tx_type": "TRANSFER",
     "amount": 100.0, "old_balance_orig": 1000.0, "new_balance_orig": 900.0, "hour_of_day": 24},
    {"sender_id": "U1", "receiver_id": "U2", "tx_type": "TRANSFER",
     "amount": 100.0, "old_balance_orig": 1000.0, "new_balance_orig": 900.0, "hour_of_day": -1},
    {"sender_id": "U1", "receiver_id": "U2", "tx_type": "CREDIT_CARD",
     "amount": 100.0, "old_balance_orig": 1000.0, "new_balance_orig": 900.0, "hour_of_day": 10},
    {"sender_id": "U1", "receiver_id": "U1", "tx_type": "TRANSFER",
     "amount": 100.0, "old_balance_orig": 1000.0, "new_balance_orig": 900.0, "hour_of_day": 10},
])
def test_malformed_payloads_return_422(client, bad_payload):
    res = client.post("/score", json=bad_payload)
    assert res.status_code == 422


def test_redis_outage_fail_open_resilience(client):
    with patch.object(r, "pipeline", side_effect=redis.ConnectionError("Connection refused")):
        # 1. Normal low-value transfer still approves in degraded mode
        normal_payload = {
            "sender_id": "USER_OUTAGE_01",
            "receiver_id": "BEN_OUTAGE_01",
            "tx_type": "TRANSFER",
            "amount": 1500.0,
            "old_balance_orig": 50000.0,
            "new_balance_orig": 48500.0,
            "hour_of_day": 14,
        }
        res_ok = client.post("/score", json=normal_payload)
        assert res_ok.status_code == 200
        data_ok = res_ok.json()
        assert data_ok["decision"] == "APPROVE"
        assert data_ok["degraded_mode"] is True
        assert data_ok["state"]["is_new_receiver"] is True
        assert data_ok["latency_ms"] < 100.0

        # 2. Account-draining attack is still BLOCKED even without Redis
        fraud_payload = {
            "sender_id": "USER_OUTAGE_02",
            "receiver_id": "MULE_OUTAGE_99",
            "tx_type": "CASH_OUT",
            "amount": 200000.0,
            "old_balance_orig": 200000.0,
            "new_balance_orig": 0.0,
            "hour_of_day": 2,
        }
        res_fraud = client.post("/score", json=fraud_payload)
        assert res_fraud.status_code == 200
        data_fraud = res_fraud.json()
        assert data_fraud["decision"] == "BLOCK"
        assert data_fraud["degraded_mode"] is True

