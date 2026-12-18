import pandas as pd
import redis
import requests

r = redis.Redis(host="localhost", port=6379, decode_responses=True)
# Reset evaluation counters before running batch evaluation
r.delete("eval:matrix", *r.keys("eval:reason:*"))

df = pd.read_csv("data/paysim.csv")
# Grab a mix of recent normal transfers and confirmed fraud transfers
sample = pd.concat([
    df[df["type"].isin(["TRANSFER", "CASH_OUT"]) & (df["isFraud"] == 0)].tail(450),
    df[df["type"].isin(["TRANSFER", "CASH_OUT"]) & (df["isFraud"] == 1)].tail(50),
]).sample(frac=1, random_state=42)

latencies = []
for _, row in sample.iterrows():
    payload = {
        "sender_id": row["nameOrig"],
        "receiver_id": row["nameDest"],
        "tx_type": row["type"],
        "amount": float(row["amount"]),
        "old_balance_orig": float(row["oldbalanceOrg"]),
        "new_balance_orig": float(row["newbalanceOrig"]),
        "hour_of_day": int(row["step"] % 24),
    }
    res = requests.post("http://127.0.0", json=payload).json()
    latencies.append(res["latency_ms"])

    # Feed actual PaySim label back into /feedback
    requests.post("http://127.0.0", json={
        "tx_id": res["tx_id"],
        "actual_fraud": bool(row["isFraud"] == 1),
    })

report = requests.get("http://127.0.0").json()
print(f"Avg Latency: {sum(latencies)/len(latencies):.2f} ms | Max: {max(latencies):.2f} ms")
print(report)
