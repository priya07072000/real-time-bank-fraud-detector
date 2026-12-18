# Real-Time Bank Transfer & Graph Fraud Detection Engine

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

### Key Features
* **Sub-100 ms Scoring:** Uses raw `xgb.Booster().inplace_predict()` on NumPy arrays and pipelined Redis reads (~8–25 ms warm latency).
* **Pre-Trained Artifact Included:** Ships with `models/xgb_fraud.json` and `models/features.pkl` (trained chronologically on PaySim, `PR-AUC: 0.9984`) so you can run the API immediately without downloading the 470 MB dataset.
* **Stateful Velocity & Graph Guardrails:** Tracks `10m`/`1h` sender bursts, cumulative outflow limits, `30m` receiver fan-in, shared device rings, and multi-hop pass-through chains (`A -> B -> C`).
* **Fail-Open Resilience:** Tight `15 ms` Redis socket timeouts and safe fallbacks keep the API responsive (`200 OK` in `degraded_mode`) even if Redis or Neo4j goes offline.
* **Live Evaluation Matrix & Threat-Hunting Agent:** Reconciles delayed ground truth via `/feedback`, exposes live `TP/FP/FN/TN` metrics via `/metrics/evaluation`, and runs an offline agent (`src/pattern_agent.py`) to auto-block emerging IP hubs.

---

## Option 1: Fastest Setup with Docker Compose (Recommended)

### Prerequisites
* [Docker Desktop](https://docker.com) (running)
* Git

### Step 1: Clone the Repository
```bash
git clone https://github.com
cd real-time-bank-fraud-detector
```

### Step 2: Start FastAPI, Redis, and Neo4j
```bash
docker compose up --build -d
```
Wait ~15–20 seconds for Neo4j and Redis healthchecks to pass, then open:
* **Interactive Swagger API Docs:** `http://localhost:8000/docs`
* **Neo4j Graph Browser:** `http://localhost:7474` (Login: `neo4j` / `fraudgraph123`)

### Step 3: Run the Automated Test Suite
```bash
docker compose exec api python -m pytest -v
```

### Step 4: (Optional) Enable Local LLM Executive Briefs with Ollama
If you want `src/pattern_agent.py` to generate plain-English threat briefs locally:
1. Install [Ollama](https://ollama.com) on your host machine (`brew install ollama` on macOS).
2. Pull the model and listen on all interfaces so Docker can reach it:
   ```bash
   ollama pull llama3.2
   OLLAMA_HOST=0.0.0.0:11434 nohup ollama serve > /tmp/ollama.log 2>&1 &
   ```
3. Run the Threat-Hunting Agent inside the container:
   ```bash
   docker compose exec api python src/pattern_agent.py
   ```

---

## Option 2: Native Local Setup (Without Docker)

### Prerequisites
* Python 3.9+
* Redis & Neo4j installed locally (e.g., via Homebrew on macOS: `brew install redis neo4j libomp`)

### Step 1: Clone & Install Dependencies
```bash
git clone https://github.com
cd real-time-bank-fraud-detector

python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

### Step 2: Start Local Services & Run the API
```bash
brew services start redis
neo4j-admin dbms set-initial-password fraudgraph123
neo4j start

python -m uvicorn src.app:app --workers 2
```

### Step 3: Run Tests & Threat-Hunting Agent
```bash
python -m pytest -v
python src/pattern_agent.py
```

---

## (Optional) Retraining the Model from Scratch

Pre-trained model files are already included in `models/`. To retrain from scratch:
1. Download the **PaySim** dataset from Kaggle (`PS_20174392719_1491204439457_log.csv`) and save it as `data/paysim.csv`.
2. Run:
   ```bash
   python src/train.py
   ```

---

## Quick API Walkthrough (`curl` / Swagger)

### 1. Score a Transfer (`POST /score`)
```bash
curl -s -X POST "http://localhost:8000/score" \
  -H "Content-Type: application/json" \
  -d '{
    "sender_id": "USER_VICTIM_09",
    "receiver_id": "MULE_ACCT_99",
    "tx_type": "CASH_OUT",
    "amount": 180000.0,
    "old_balance_orig": 180000.0,
    "new_balance_orig": 0.0,
    "hour_of_day": 15,
    "device_id": "DEV_99",
    "ip_address": "103.21.58.44"
  }' | python -m json.tool
```

### 2. Submit Ground Truth (`POST /feedback`) & View Evaluation Matrix (`GET /metrics/evaluation`)
```bash
# Replace TX_ID with the "tx_id" returned by /score
curl -s -X POST "http://localhost:8000/feedback" \
  -H "Content-Type: application/json" \
  -d '{"tx_id": "TX_ID", "actual_fraud": true}' | python -m json.tool

curl -s "http://localhost:8000/metrics/evaluation" | python -m json.tool
```

### 3. Visualize Mule Rings in Neo4j Browser (`http://localhost:7474`)
```cypher
MATCH (a:Account)-[r]->(target)
WHERE target:Account OR target:Device OR target:IP
RETURN a, r, target LIMIT 50
```

---

## Project Structure

```text
real-time-bank-fraud-detector/
├── Dockerfile                    # FastAPI + XGBoost container image
├── docker-compose.yml            # Orchestrates FastAPI, Redis & Neo4j
├── requirements.txt              # Python dependencies
├── data/                         # Place paysim.csv here if retraining (gitignored)
├── models/
│   ├── xgb_fraud.json            # Pre-trained XGBoost Booster artifact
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
