# Real-Time Bank Transfer & Graph Fraud Detection Engine (`bank-fraud-rt`)

A low-latency ((:Account)                      │
                       │    • (:Account)-[:USED_DEVICE]->(:Device)                │
                       │    • (:Account)-[:FROM_IP]->(:IP)                        │
                       │         │                                                │
                       │         ▼                                                │
                       │  Threat-Hunting Agent (src/pattern_agent.py)             │
                       │    • Mines Neo4j IP/Device hubs & circular wash loops    │
                       │    • Audits Redis false negatives & rule precision       │
                       │    • Enforces blocklist:ip & generates Llama 3.2 briefs  │
                       └──────────────────────────────────────────────────────────┘
```

### Key Architectural Highlights
* **Sub-100 ms Inference Budget:** Uses raw `xgb.Booster().inplace_predict()` on NumPy arrays and single-round-trip Redis pipelines, achieving **~8–25 ms** end-to-end warm API latency.
* **Leak-Free Temporal Training:** Trained chronologically on the **PaySim** dataset (`PR-AUC: 0.9984`) with rolling sub-hour behavioral windows (`10m` and `1h`) aligned to online Redis logic to prevent training-serving skew.
* **Hybrid ML + Deterministic Guardrails:** Pairs XGBoost probabilities with explicit velocity, balance-drain (`drain_ratio`), receiver fan-in, and shared-device rules.
* **True-Cause Explainability:** Returns top-3 TreeSHAP (`pred_contribs=True`) and rule reason codes—suppressing noisy ML explanations when a block is triggered purely by deterministic graph/IP rules.
* **Fail-Open Resilience:** Tight `15 ms` Redis socket timeouts and graceful fallback defaults ensure payment scoring stays online (`200 OK` in `degraded_mode`) even during a Redis or Neo4j outage.

---

## Project Structure

```text
bank-fraud-rt/
├── docker-compose.yml            # Redis & Neo4j services
├── requirements.txt              # Python dependencies
├── data/
│   └── paysim.csv                # PaySim bank transfer dataset
├── models/
│   ├── xgb_fraud.json            # Exported XGBoost Booster artifact
│   └── features.pkl              # Ordered 11-feature schema
├── src/
│   ├── train.py                  # Chronological feature engineering & XGBoost training
│   ├── app.py                    # FastAPI real-time scorer, feedback & evaluation API
│   ├── graph_sync.py             # Neo4j entity graph writer & mule-ring propagator
│   ├── pattern_agent.py          # Offline threat-hunting agent + Ollama LLM brief
│   └── simulator.py              # Live stream latency & evaluation benchmark
└── tests/
    ├── test_api.py               # Functional, velocity, schema (422) & fail-open tests
    └── test_graph_and_fanin.py   # Mule fan-in & multi-hop pass-through graph tests
```

---

## Quickstart Setup

### 1. Install Dependencies
```bash
python -m pip install -r requirements.txt
# macOS users also require OpenMP for XGBoost:
brew install libomp
```

### 2. Start Infrastructure (`Redis`, `Neo4j`, and optional `Ollama`)
```bash
# Start Redis & Neo4j
docker compose up -d
# (Or natively via Homebrew: `brew services start redis` and `neo4j start`)

# Optional: Enable local open-source LLM executive briefs
brew services start ollama
ollama pull llama3.2
```

### 3. Train the Model & Launch the Scoring API
```bash
python src/train.py
python -m uvicorn src.app:app --workers 2
```
Open interactive Swagger docs at **`http://127.0.0`** and Neo4j Browser at **`http://localhost:7474`**.

---

## API Endpoints

### `POST /score` — Real-Time Transfer Risk Scoring
Validates input constraints (`amount > 0`, `0  Account, Device, and IP links
MATCH (a:Account)-[r]->(target)
WHERE target:Account OR target:Device OR target:IP
RETURN a, r, target LIMIT 50
```

---

## Automated Test Suite

Run the full `pytest` suite covering normal approvals, account drains, 10-minute velocity bursts, ₹2,00,000 1-hour cumulative limits, receiver fan-in rings, multi-hop pass-through chains, Pydantic `422` domain validation, and mocked Redis-outage fail-open behavior:

```bash
python -m pytest -v
```
