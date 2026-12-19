import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, classification_report

# 1. Load and filter to bank transfer/cash-out types where fraud occurs
df = pd.read_csv("data/paysim.csv")
df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()

# 2. Simulate sub-hour timestamps within each 1-hour PaySim step
rng = np.random.default_rng(42)
df["ts_sec"] = df["step"] * 3600 + rng.integers(0, 3600, size=len(df))

# Sort by sender + timestamp first so groupby(..., sort=False) preserves exact row order
df = df.sort_values(["nameOrig", "ts_sec"]).reset_index(drop=True)
df["tx_dt"] = pd.to_datetime(df["ts_sec"], unit="s")

# 3. Domain & behavioral features (must match online Redis logic)
df["is_transfer"] = (df["type"] == "TRANSFER").astype(int)
df["hour_of_day"] = df["step"] % 24
df["drain_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1.0)
df["orig_balance_diff"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]

# Rolling time-window aggregations per sender (10 minutes = 600s, 1 hour = 3600s)
df["tx_count_10m"] = (
    df.groupby("nameOrig", sort=False)
      .rolling("600s", on="tx_dt")["amount"]
      .count()
      .to_numpy() - 1
)
df["spend_sum_10m"] = (
    df.groupby("nameOrig", sort=False)
      .rolling("600s", on="tx_dt")["amount"]
      .sum()
      .to_numpy() - df["amount"].to_numpy()
)
df["tx_count_1h"] = (
    df.groupby("nameOrig", sort=False)
      .rolling("3600s", on="tx_dt")["amount"]
      .count()
      .to_numpy() - 1
)
df["spend_sum_1h"] = (
    df.groupby("nameOrig", sort=False)
      .rolling("3600s", on="tx_dt")["amount"]
      .sum()
      .to_numpy() - df["amount"].to_numpy()
)

# 4. Re-sort chronologically by global timestamp for leak-free beneficiary tracking & splitting
df = df.sort_values("ts_sec").reset_index(drop=True)

# Track if sender has paid this receiver before (chronological cumulative count)
df["pair_tx_before"] = df.groupby(["nameOrig", "nameDest"]).cumcount()
df["is_new_receiver"] = (df["pair_tx_before"] == 0).astype(int)

FEATURES = [
    "amount", "oldbalanceOrg", "is_transfer", "hour_of_day",
    "drain_ratio", "orig_balance_diff", "is_new_receiver",
    "tx_count_10m", "spend_sum_10m", "tx_count_1h", "spend_sum_1h"
]
TARGET = "isFraud"

# 5. Chronological 3-way split: 70% Train, 15% Validation, 15% Test
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

X_train, y_train = train_df[FEATURES], train_df[TARGET]
X_val, y_val = val_df[FEATURES], val_df[TARGET]
X_test, y_test = test_df[FEATURES], test_df[TARGET]

neg_pos_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.10,
    scale_pos_weight=neg_pos_ratio,
    eval_metric="aucpr",
    early_stopping_rounds=20,
    tree_method="hist",
    n_jobs=4,
    random_state=42,
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=50,
)

# 6. Evaluate on completely unseen Test set
probs = model.predict_proba(X_test)[:, 1]
pr_auc = average_precision_score(y_test, probs)
print(f"\nBest Iteration: {model.best_iteration} | Unseen Test PR-AUC: {pr_auc:.4f}")
print(classification_report(y_test, (probs > 0.70).astype(int)))


# Save raw Booster for ultra-fast (<2ms) single-row inference
model.get_booster().save_model("models/xgb_fraud.json")
joblib.dump(FEATURES, "models/features.pkl")
