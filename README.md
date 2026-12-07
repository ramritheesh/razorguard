# RazorGuard

An explainable payment fraud detection and risk scoring prototype combining behavioral feature engineering, XGBoost classification, business-cost threshold optimization, SHAP explanations, a FastAPI REST service, and an interactive React dashboard.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-FF6600)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-6f42c1)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)

---

## Problem Statement

Static threshold rules (such as blocking every transaction above a fixed rupee amount) trigger high false-positive friction on legitimate high-value payments while missing smaller anomalous transactions on unfamiliar devices or locations. RazorGuard scores each incoming payment against customer, device, and merchant behavioral history, selects a decision threshold using asymmetric false-positive vs. false-negative costs, and returns human-readable reasons alongside local SHAP attributions.

---

## Key Features

- **Behavioral & Velocity Feature Pipeline (`src/features/transaction_features.py`, `src/risk/live_features.py`):** Computes chronological customer average amounts, `amount_ratio`, `merchant_amount_ratio`, new-device/new-location flags, device-sharing counts, unusual-hour flags, and rolling 5-minute / 1-hour / 24-hour transaction velocity.
- **Cost-Sensitive XGBoost Classifier (`src/models/train.py`):** Handles class imbalance via `scale_pos_weight` inside a scikit-learn `Pipeline` (`SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` + `XGBClassifier`) and sweeps validation thresholds (`0.05`–`0.95`) to minimize total business cost (`FALSE_POSITIVE_COST = ₹20`, `FALSE_NEGATIVE_COST = ₹500`).
- **Three-Tier Decisioning & Reason Codes (`src/risk/risk_engine.py`):** Maps predicted fraud probability against the saved threshold (`0.18` in `models/risk_config.json`) into `ALLOW` (`< 0.09`), `REVIEW` (`0.09–0.18`), or `BLOCK` (`>= 0.18`), alongside rule-derived reason strings.
- **SHAP Local Explanations:** Uses `shap.TreeExplainer` on the transformed feature vector to surface the top 8 contributing features for each scored transaction.
- **FastAPI Service & React Frontend:** The backend exposes live transaction scoring (`POST /risk/score`) and dataset analytics endpoints (`/dashboard/*`), while the Vite/React UI (`frontend/src/App.jsx`) consumes `GET /health` and `POST /risk/score` with preset scenarios, session tracking, and custom HTML/CSS SHAP factor bars.

---

## Architecture Overview

```mermaid
flowchart LR
    Tx["Raw Transaction JSON"] --> Live["Live Feature Engine (src/risk/live_features.py)"]
    Hist[("data/synthetic/transactions.csv")] --> Live
    Live --> Pipe["XGBoost Pipeline (models/razorguard_xgboost_pipeline.pkl)"]
    Pipe -->|Fraud Probability| Decision["Risk Engine (Threshold 0.18 -> ALLOW / REVIEW / BLOCK)"]
    Pipe -->|Transformed Features| SHAP["SHAP TreeExplainer (Top 8 Factors)"]
    Decision --> API["FastAPI REST API (src/api/main.py)"]
    SHAP --> API
    API --> UI["React Dashboard (frontend/)"]
```

---

## Dataset, Training & Evaluation Methodology

- **Dataset (`src/data/generator.py`):** Synthetic transaction generator producing `10,000` transactions across `2,000` customers and `100` merchants with a `3%` target fraud rate (`RANDOM_SEED = 42`). Saved at `data/synthetic/transactions.csv` and engineered into `data/processed/features.csv`.
- **Chronological Split (`src/models/train.py`):** Transactions are sorted by `timestamp` and split chronologically (`70%` train / `15%` validation / `15%` test) to prevent future leakage; IDs (`transaction_id`, `customer_id`, `device_id`, `merchant_id`) and `timestamp` are dropped prior to training.
- **Model & Threshold Selection:** Trains `XGBClassifier` (`n_estimators=300`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=3`, `gamma=0.1`) on the training split and selects threshold `0.18` on the validation split by minimizing `fp * 20 + fn * 500`.

### Recorded Held-Out Test Metrics (`models/risk_config.json`)

| Metric | Value | Notes |
|---|---:|---|
| ROC-AUC | **0.9055** | Threshold-independent ranking metric |
| Selected Threshold | **0.18** | Chosen on validation set via cost optimization |
| Precision | **0.3250** | `26 / (26 + 54)` |
| Recall | **0.6190** | `26 / (26 + 16)` |
| F1 Score | **0.4262** | Harmonic mean at threshold `0.18` |

**Test Confusion Matrix (documented in initial evaluation run, `N=1,500`):** `TN = 1404`, `FP = 54`, `FN = 16`, `TP = 26`.

---

## Technology Stack & Project Structure

- **Backend & ML:** Python, FastAPI, Uvicorn, Pydantic, XGBoost, scikit-learn, SHAP, pandas, NumPy, joblib
- **Frontend:** React 19, Vite 8, Oxlint (`recharts` is listed in `frontend/package.json` but not imported in source)

```text
razorguard/
├── data/
│   ├── synthetic/transactions.csv       # 10,000 generated synthetic transactions
│   └── processed/features.csv           # Engineered behavioral feature dataset
├── models/
│   ├── razorguard_xgboost_pipeline.pkl  # Serialized sklearn + XGBoost pipeline
│   └── risk_config.json                 # Cost-optimized threshold & recorded metrics
├── src/
│   ├── api/
│   │   ├── main.py                      # FastAPI app (/, /health, /risk/score)
│   │   └── dashboard.py                 # /dashboard/* analytics endpoints
│   ├── data/generator.py                # Synthetic dataset generator
│   ├── features/transaction_features.py # Offline feature engineering pipeline
│   ├── models/train.py                  # Chronological split, cost tuning, XGBoost training
│   └── risk/
│       ├── risk_engine.py               # Scoring, decisioning, reason codes, SHAP
│       ├── live_features.py             # Request-time feature calculation against CSV history
│       └── explanations.py              # Standalone SHAP CLI demo script
├── frontend/                            # React 19 + Vite UI
├── requirements.txt                     # Unpinned Python dependencies
└── .gitignore
```

---

## Installation & Running Locally

Run backend commands from the repository root (`razorguard/`).

### 1. Backend Setup
```bash
git clone https://github.com/ramritheesh/razorguard.git
cd razorguard

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Start the FastAPI server from the repository root:
```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```
- API root / Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 2. Frontend Setup
```bash
cd frontend
npm ci
npm run dev
```
- Open the Vite URL (typically `http://localhost:5173`). CORS in `src/api/main.py` allows `http://localhost:5173` and `http://127.0.0.1:5173`.

### 3. Optional: Regenerate Data & Retrain Model
```bash
# Run from repository root
python src/data/generator.py
python src/features/transaction_features.py
python src/models/train.py
```

---

## API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Service metadata (`XGBoost`, `SHAP`) |
| `GET` | `/health` | Health status check |
| `POST` | `/risk/score` | Score a raw transaction and return decision, reasons, SHAP factors, and engineered features |
| `GET` | `/dashboard/health` | Dashboard router health check |
| `GET` | `/dashboard/overview` | Total/fraud transaction counts, fraud rate, and amounts |
| `GET` | `/dashboard/fraud-patterns` | Breakdown by fraud pattern |
| `GET` | `/dashboard/recent-fraud` | Recent flagged transactions |
| `GET` | `/dashboard/summary` | Aggregate dashboard summary |

*Example scoring request:*
```bash
curl -X POST http://127.0.0.1:8000/risk/score \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST_00100",
    "merchant_id": "MERCH_0051",
    "device_id": "DEV_NEW_99999",
    "merchant_category": "electronics",
    "payment_method": "UPI",
    "location": "Mumbai",
    "amount": 8500,
    "timestamp": "2026-01-30T02:00:00"
  }'
```

---

## Testing & CI Status

- **Automated Tests:** **None currently exist** in the repository (`0` test files).
- **CI/CD:** **None configured** (`.github/workflows/` is absent).
- **Frontend Lint:** `npm run lint` (`oxlint`) is defined in `frontend/package.json` (not verified in this review).

---

## Limitations, Security & Engineering Notes

- **Synthetic Data Only:** All metrics come from generated synthetic data (`src/data/generator.py`), not production payment traffic.
- **Unpinned Dependencies & Pickled Model:** `requirements.txt` contains unpinned package names; loading `models/razorguard_xgboost_pipeline.pkl` with mismatched `scikit-learn` or `xgboost` versions can produce warnings or break deserialization.
- **Import-Time Relative File Coupling:** `src/risk/risk_engine.py` loads `models/razorguard_xgboost_pipeline.pkl` and `models/risk_config.json` at module import time using relative paths, so the API must be launched from the repository root.
- **Per-Request Disk I/O:** `src/risk/live_features.py` reads `data/synthetic/transactions.csv` via `pd.read_csv()` on every `/risk/score` request rather than caching or querying an indexed database.
- **API Error Handling & Security:** `POST /risk/score` in `src/api/main.py` does not wrap `score_transaction()` in exception handling (invalid timestamps will return unhandled HTTP 500 errors), and no authentication or rate limiting is implemented.
- **Frontend Integration & Unused Dependencies:** `frontend/src/App.jsx` only calls `GET /health` and `POST /risk/score` (it does not fetch the backend `/dashboard/*` routes), and `recharts` in `frontend/package.json` is not imported or rendered in `frontend/src/`.
- **Visuals & Licensing:** No UI screenshots or `LICENSE` file are currently included in the repository; `frontend/README.md` and `frontend/src/assets/hero.png` remain from the Vite template.

---

## Author

**Ram Ritheesh**
- GitHub: [github.com/ramritheesh](https://github.com/ramritheesh)
- LinkedIn: [linkedin.com/in/k-v-ram-ritheesh-068122300](https://www.linkedin.com/in/k-v-ram-ritheesh-068122300/)
