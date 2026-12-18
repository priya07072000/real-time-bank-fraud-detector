import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal, Optional
import joblib
import numpy as np
import redis
import xgboost as xgb
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator
from src.graph_sync import record_and_analyze_graph
import os

logger = logging.getLogger("fraud_scorer")

import os

r = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
    decode_responses=True,
    socket_connect_timeout=0.015,
    socket_timeout=0.015,
)


booster = xgb.Booster()
booster.load_model("models/xgb_fraud.json")
FEATURES = joblib.load("models/features.pkl")

REASON_LABELS = {
    "amount": "Unusually high transfer amount",
    "oldbalanceOrg": "Account balance profile anomaly",
    "is_transfer": "High-risk transfer channel",
    "hour_of_day": "Unusual transaction hour",
    "drain_ratio": "High percentage of account balance drained",
    "orig_balance_diff": "Ledger balance discrepancy detected",
    "is_new_receiver": "First-time transfer to this beneficiary",
    "tx_count_10m": "Rapid transfer burst in last 10 minutes",
    "spend_sum_10m": "High cumulative spend in last 10 minutes",
    "tx_count_1h": "High transfer frequency in last 1 hour",
    "spend_sum_1h": "High cumulative spend in last 1 hour",
    "receiver_fan_in_30m": "Mule fan-in: multiple senders paying same receiver",
    "graph_mule_flag": "Account linked to mule or shared-device ring",
    "shared_device_accounts": "Multiple distinct accounts operating from same device",
    "blocked_ip": "IP address flagged on Threat-Hunting Agent blocklist",

}

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        r.ping()
    except redis.RedisError as exc:
        logger.warning("Redis unavailable at startup; starting in fail-open mode: %s", exc)
    dummy = np.zeros((1, len(FEATURES)), dtype=np.float32)
    booster.inplace_predict(dummy)
    booster.predict(xgb.DMatrix(dummy, feature_names=FEATURES), pred_contribs=True)
    yield

app = FastAPI(title="Real-Time Bank Transfer & Graph Fraud Scorer", lifespan=lifespan)

class TransferEvent(BaseModel):
    tx_id: Optional[str] = None
    sender_id: str = Field(..., min_length=1)
    receiver_id: str = Field(..., min_length=1)
    tx_type: Literal["TRANSFER", "CASH_OUT"]
    amount: float = Field(..., gt=0)
    old_balance_orig: float = Field(..., ge=0)
    new_balance_orig: float = Field(..., ge=0)
    hour_of_day: int = Field(..., ge=0, le=23)
    device_id: Optional[str] = Field(default=None, min_length=1)
    ip_address: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_distinct_accounts(self):
        if self.sender_id.strip() == self.receiver_id.strip():
            raise ValueError("sender_id and receiver_id must be different accounts")
        return self

def get_top_reasons(row: np.ndarray, top_k: int = 3):
    contribs = booster.predict(xgb.DMatrix(row, feature_names=FEATURES), pred_contribs=True)[0][:-1]
    top_indices = np.argsort(contribs)[::-1]
    reasons = []
    for idx in top_indices:
        if contribs[idx] > 0.1:
            feat = FEATURES[idx]
            reasons.append({
                "feature": feat,
                "reason": REASON_LABELS.get(feat, feat),
                "shap_impact": round(float(contribs[idx]), 3),
            })
        if len(reasons) == top_k:
            break
    return reasons

def evaluate_behavioral_and_graph_rules(
    tx: TransferEvent,
    tx_count_10m: int,
    spend_sum_1h: float,
    is_new_receiver: int,
    unique_senders_30m: int,
    other_device_accounts: int,
    sender_mule_tag: Optional[str],
    receiver_mule_tag: Optional[str],
    is_blocked_ip: bool = False,
):
    triggered = []
    if sender_mule_tag or receiver_mule_tag:
        tag = sender_mule_tag or receiver_mule_tag
        triggered.append({
            "feature": "graph_mule_flag",
            "reason": f"Graph mule-ring alert ({tag})",
            "shap_impact": 1.5,
        })
    if other_device_accounts >= 2:
        triggered.append({
            "feature": "shared_device_accounts",
            "reason": f"Device farm alert: {other_device_accounts + 1} accounts linked to this device",
            "shap_impact": 1.3,
        })
    if unique_senders_30m >= 4:
        triggered.append({
            "feature": "receiver_fan_in_30m",
            "reason": f"Mule fan-in: receiver collected funds from {unique_senders_30m + 1} senders in 30m",
            "shap_impact": 1.2,
        })
    if tx_count_10m >= 4:
        triggered.append({
            "feature": "tx_count_10m",
            "reason": f"Velocity burst: {tx_count_10m + 1} transfers in 10 minutes",
            "shap_impact": 1.0,
        })
    if (spend_sum_1h + tx.amount) >= 200000.0:
        triggered.append({
            "feature": "spend_sum_1h",
            "reason": f"Cumulative 1h outflow ₹{spend_sum_1h + tx.amount:,.0f} exceeds ₹2,00,000 limit",
            "shap_impact": 1.0,
        })
    if is_new_receiver == 1 and tx.amount >= 50000.0:
        triggered.append({
            "feature": "is_new_receiver",
            "reason": "High-value transfer to a first-time beneficiary",
            "shap_impact": 0.8,
        })
    if is_blocked_ip:
        triggered.append({
            "feature": "blocked_ip",
            "reason": f"Agent IP blocklist match ({tx.ip_address})",
            "shap_impact": 1.6,
        })
    return triggered

@app.post("/score")
def score_transfer(tx: TransferEvent, background_tasks: BackgroundTasks):
    t0 = time.perf_counter()
    now = time.time()
    ten_mins_ago = now - 600
    thirty_mins_ago = now - 1800
    one_hour_ago = now - 3600

    tx_id = tx.tx_id or f"TX_{uuid.uuid4().hex[:12]}"
    vel_key = f"vel:{tx.sender_id}"
    ben_key = f"ben:{tx.sender_id}"
    in_vel_key = f"in_vel:{tx.receiver_id}"
    dev_key = f"dev_accts:{tx.device_id}" if tx.device_id else None

    redis_available = True
    tx_count_1h = 0
    spend_sum_1h = 0.0
    tx_count_10m = 0
    spend_sum_10m = 0.0
    is_new_receiver = 1
    unique_senders_30m = 0
    other_device_accounts = 0
    sender_mule_tag = None
    receiver_mule_tag = None
    is_blocked_ip= False

    try:
        pipe = r.pipeline()
        pipe.zremrangebyscore(vel_key, "-inf", one_hour_ago)
        pipe.zrange(vel_key, 0, -1, withscores=True)
        pipe.sismember(ben_key, tx.receiver_id)
        pipe.zremrangebyscore(in_vel_key, "-inf", thirty_mins_ago)
        pipe.zrange(in_vel_key, 0, -1)
        pipe.get(f"graph:mule:{tx.sender_id}")
        pipe.get(f"graph:mule:{tx.receiver_id}")
        if dev_key:
            pipe.smembers(dev_key)
        if tx.ip_address:
            pipe.sismember("blocklist:ip", tx.ip_address)

        results = pipe.execute()
        _, recent_entries, known_receiver, _, inbound_entries, sender_mule_tag, receiver_mule_tag = results[:7]
        idx = 7
        raw_dev_members = results[idx] if dev_key else set()
        if dev_key:
            idx += 1
            is_blocked_ip = bool(results[idx]) if tx.ip_address else False


        tx_count_1h = len(recent_entries)
        for member, ts in recent_entries:
            amt = float(member.split(":")[1])
            spend_sum_1h += amt
            if ts >= ten_mins_ago:
                tx_count_10m += 1
                spend_sum_10m += amt

        is_new_receiver = 0 if known_receiver else 1

        distinct_senders = {item.split(":")[0] for item in inbound_entries}
        distinct_senders.discard(tx.sender_id)
        unique_senders_30m = len(distinct_senders)

        if dev_key:
            device_members = set(raw_dev_members)
            device_members.discard(tx.sender_id)
            other_device_accounts = len(device_members)
    except redis.RedisError as exc:
        redis_available = False
        logger.warning("Redis read failed (fail-open active): %s", exc)

    is_transfer = 1 if tx.tx_type == "TRANSFER" else 0
    drain_ratio = tx.amount / (tx.old_balance_orig + 1.0)
    orig_balance_diff = tx.old_balance_orig - tx.amount - tx.new_balance_orig

    row = np.array([[
        tx.amount, tx.old_balance_orig, is_transfer, tx.hour_of_day,
        drain_ratio, orig_balance_diff, is_new_receiver,
        tx_count_10m, spend_sum_10m, tx_count_1h, spend_sum_1h,
    ]], dtype=np.float32)

    risk_score = float(booster.inplace_predict(row)[0])
    rule_reasons = evaluate_behavioral_and_graph_rules(
        tx,
        tx_count_10m,
        spend_sum_1h,
        is_new_receiver,
        unique_senders_30m,
        other_device_accounts,
        sender_mule_tag,
        receiver_mule_tag,
        is_blocked_ip
    )

    if risk_score >= 0.75 or len(rule_reasons) >= 2 or sender_mule_tag or receiver_mule_tag or is_blocked_ip:
        decision = "BLOCK"
    elif risk_score >= 0.30 or len(rule_reasons) == 1:
        decision = "STEP_UP_OTP"
    else:
        decision = "APPROVE"

    top_reasons = (rule_reasons + get_top_reasons(row))[:3] if decision != "APPROVE" else []

    if redis_available:
        try:
            pipe = r.pipeline()
            if decision != "BLOCK":
                pipe.zadd(vel_key, {f"{uuid.uuid4().hex[:8]}:{tx.amount}": now})
                pipe.expire(vel_key, 3600)
                pipe.sadd(ben_key, tx.receiver_id)
                pipe.zadd(in_vel_key, {f"{tx.sender_id}:{tx_id}": now})
                pipe.expire(in_vel_key, 1800)
                if dev_key:
                    pipe.sadd(dev_key, tx.sender_id)
                    pipe.expire(dev_key, 86400)

            audit_record = {
                "tx_id": tx_id,
                "amount": tx.amount,
                "decision": decision,
                "risk_score": round(risk_score, 4),
                "top_features": [item["feature"] for item in top_reasons],
                "actual_fraud": None,
            }
            pipe.setex(f"eval:tx:{tx_id}", 7 * 86400, json.dumps(audit_record))
            pipe.execute()
        except redis.RedisError as exc:
            redis_available = False
            logger.warning("Redis write failed (fail-open active): %s", exc)

    if decision != "BLOCK":
        background_tasks.add_task(
            record_and_analyze_graph,
            tx_id,
            tx.sender_id,
            tx.receiver_id,
            tx.amount,
            now,
            tx.device_id,
            tx.ip_address,
        )

    latency_ms = (time.perf_counter() - t0) * 1000
    return {
        "tx_id": tx_id,
        "decision": decision,
        "risk_score": round(risk_score, 4),
        "degraded_mode": not redis_available,
        "reasons": top_reasons,
        "state": {
            "is_new_receiver": bool(is_new_receiver),
            "tx_count_10m": tx_count_10m,
            "spend_sum_10m": round(spend_sum_10m, 2),
            "tx_count_1h": tx_count_1h,
            "spend_sum_1h": round(spend_sum_1h, 2),
            "receiver_fan_in_30m": unique_senders_30m,
            "other_device_accounts": other_device_accounts,
            "graph_mule_flag": sender_mule_tag or receiver_mule_tag,
            "blocked_ip": is_blocked_ip,
        },
        "latency_ms": round(latency_ms, 2),
    }

class FeedbackEvent(BaseModel):
    tx_id: str = Field(..., min_length=1)
    actual_fraud: bool
    verified_reason: Optional[str] = None

@app.post("/feedback")
def submit_ground_truth(fb: FeedbackEvent):
    raw = r.get(f"eval:tx:{fb.tx_id}")
    if not raw:
        raise HTTPException(status_code=404, detail=f"Transaction {fb.tx_id} not found in audit log")

    record = json.loads(raw)
    if record.get("actual_fraud") is not None:
        raise HTTPException(status_code=409, detail=f"Feedback already recorded for {fb.tx_id}")

    record["actual_fraud"] = fb.actual_fraud
    record["verified_reason"] = fb.verified_reason

    flagged = record["decision"] in ("BLOCK", "STEP_UP_OTP")
    pipe = r.pipeline()
    pipe.setex(f"eval:tx:{fb.tx_id}", 7 * 86400, json.dumps(record))

    if flagged and fb.actual_fraud:
        pipe.hincrby("eval:matrix", "tp", 1)
        pipe.hincrbyfloat("eval:matrix", "saved_amount", record["amount"])
    elif flagged and not fb.actual_fraud:
        pipe.hincrby("eval:matrix", "fp", 1)
    elif not flagged and fb.actual_fraud:
        pipe.hincrby("eval:matrix", "fn", 1)
        pipe.hincrbyfloat("eval:matrix", "missed_amount", record["amount"])
    else:
        pipe.hincrby("eval:matrix", "tn", 1)

    for feat in record["top_features"]:
        outcome_key = "true_hits" if fb.actual_fraud else "false_alarms"
        pipe.hincrby(f"eval:reason:{feat}", outcome_key, 1)

    pipe.execute()
    return {"status": "recorded", "tx_id": fb.tx_id, "decision": record["decision"], "actual_fraud": fb.actual_fraud}

@app.get("/metrics/evaluation")
def get_evaluation_matrix():
    raw_matrix = r.hgetall("eval:matrix")
    tp = int(raw_matrix.get("tp", 0))
    fp = int(raw_matrix.get("fp", 0))
    fn = int(raw_matrix.get("fn", 0))
    tn = int(raw_matrix.get("tn", 0))
    saved_amt = float(raw_matrix.get("saved_amount", 0.0))
    missed_amt = float(raw_matrix.get("missed_amount", 0.0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    reason_stats = {}
    for feat in REASON_LABELS.keys():
        stats = r.hgetall(f"eval:reason:{feat}")
        if stats:
            hits = int(stats.get("true_hits", 0))
            alarms = int(stats.get("false_alarms", 0))
            reason_stats[feat] = {
                "true_fraud_hits": hits,
                "false_alarms": alarms,
                "reason_precision": round(hits / (hits + alarms), 4),
            }

    return {
        "total_evaluated": tp + fp + fn + tn,
        "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        "metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "false_positive_rate": round(fpr, 4),
        },
        "financial_impact": {
            "fraud_amount_blocked": round(saved_amt, 2),
            "fraud_amount_missed": round(missed_amt, 2),
        },
        "reason_code_accuracy": reason_stats,
    }
