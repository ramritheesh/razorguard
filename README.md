# 🛡️ RazorGuard

### AI-Powered Transaction Fraud Detection & Risk Intelligence Platform

RazorGuard is an AI-powered transaction fraud detection platform designed to identify suspicious payment behavior and provide explainable risk decisions.

The system combines **XGBoost machine learning, behavioral feature engineering, SHAP explainability, live transaction features, and FastAPI** to analyze transactions and determine whether they should be:

**ALLOW → REVIEW → BLOCK**

Unlike a traditional rule-based fraud system, RazorGuard doesn't just identify a suspicious transaction. It also explains **why the transaction was considered risky**.

---

## 🚀 Features

### 🤖 AI Fraud Detection

RazorGuard uses an **XGBoost classifier** to estimate the probability that a transaction is fraudulent.

The model considers:

- Transaction amount
- Customer transaction history
- Device behavior
- Location behavior
- Merchant behavior
- Transaction velocity
- Time-based behavior
- Amount anomalies
- Device sharing patterns

---

### 📊 Risk Scoring

Every transaction receives a risk assessment containing:

```text
Risk Score
Fraud Probability
Risk Level
Decision
Risk Reasons
SHAP Explanation
Behavioral Features
```

Example:

```text
Risk Score        : 100 / 100
Fraud Probability : 99.99%
Risk Level        : HIGH
Decision          : BLOCK
```

---

### 🧠 Explainable AI with SHAP

RazorGuard uses **SHAP (SHapley Additive exPlanations)** to identify the features that contributed most strongly to the model's prediction.

Example:

```text
Top Risk Factors

New Location          +2.60
Amount Ratio          +2.39
New Device            +2.00
Amount                +0.68
Customer Transactions +0.36
```

This makes the model easier for fraud analysts to understand and investigate.

---

### 🔍 Behavioral Intelligence

Instead of analyzing a transaction in isolation, RazorGuard compares the transaction against historical behavioral patterns.

The system evaluates:

```text
Customer History
        +
Device Behavior
        +
Location Behavior
        +
Merchant Behavior
        +
Transaction Velocity
        +
Time Behavior
        +
Transaction Amount
        ↓
AI Risk Score
        ↓
Explainable Decision
```

---

### ⚡ Real-Time Risk API

RazorGuard exposes the fraud detection engine through a FastAPI REST endpoint.

```http
POST /risk/score
```

The frontend can send a transaction to the API and receive the risk decision and explanation.

---

### 🖥️ Interactive React Dashboard

The frontend provides:

- Transaction analysis
- Risk score visualization
- Fraud probability
- Allow / Review / Block decision
- SHAP explanations
- Behavioral signals
- Recent transaction activity
- API status
- Model status
- Fraud investigation information

---

# 🏗️ System Architecture

```text
                         TRANSACTION
                              │
                              ▼
                  ┌─────────────────────┐
                  │   Live Feature      │
                  │      Engine         │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │      XGBoost        │
                  │  Fraud Classifier   │
                  └──────────┬──────────┘
                             │
                     Fraud Probability
                             │
                ┌────────────┴────────────┐
                │                         │
                ▼                         ▼
        ┌──────────────┐          ┌──────────────┐
        │ Risk Engine  │          │     SHAP     │
        │              │          │ Explainability│
        └──────┬───────┘          └──────┬───────┘
               │                         │
               └────────────┬────────────┘
                            │
                            ▼
                   ┌─────────────────┐
                   │    FastAPI      │
                   │   REST API      │
                   └────────┬────────┘
                            │
                            ▼
                   ┌─────────────────┐
                   │ React Dashboard │
                   └─────────────────┘
```

---

# 🧠 Machine Learning Pipeline

The RazorGuard model uses both categorical and numerical features.

## Categorical Features

```text
merchant_category
payment_method
location
```

## Numerical Features

```text
amount
hour
day_of_week
is_weekend
is_night

customer_transaction_count
customer_avg_amount
amount_ratio

device_transaction_count
previous_device_customer_count
device_customer_count

merchant_transaction_count
merchant_avg_amount
merchant_amount_ratio

transactions_last_5min
transactions_last_1h
transactions_last_24h

is_new_device
is_new_location

high_amount_anomaly
high_velocity
device_sharing_risk
unusual_time
```

---

# 📈 Model Performance

The current RazorGuard XGBoost model was evaluated on a held-out test set.

```text
ROC-AUC: 0.9055
```

At the selected operating threshold:

```text
Threshold : 0.18

Precision : 0.3250
Recall    : 0.6190
F1 Score  : 0.4262
```

## Test Confusion Matrix

```text
                       Predicted
                   Normal     Fraud

Actual Normal       1404        54
Actual Fraud          16        26
```

The model uses a configurable decision threshold selected through a **business-cost optimization approach**.

This allows RazorGuard to consider the operational impact of false positives and false negatives rather than optimizing for accuracy alone.

> Model metrics may change when the dataset, random seed, feature engineering, or model configuration changes.

---

# 💰 Cost-Aware Decisioning

Fraud detection is a business decision as well as a machine learning problem.

A false positive can incorrectly block a legitimate customer.

A false negative can allow a fraudulent transaction to succeed.

RazorGuard therefore uses configurable risk thresholds and business-cost optimization.

```text
                 Transaction
                      │
                      ▼
               Fraud Probability
                      │
                      ▼
               Risk Threshold
                      │
          ┌───────────┼───────────┐
          ▼           ▼           ▼
        ALLOW       REVIEW       BLOCK
```

This provides a more practical approach to fraud decisioning.

---

# 🚦 Risk Decisions

RazorGuard converts the model's output into operational decisions.

```text
LOW RISK
   │
   ▼
ALLOW
```

```text
MEDIUM RISK
   │
   ▼
REVIEW
```

```text
HIGH RISK
   │
   ▼
BLOCK
```

The system also generates human-readable reasons.

Example:

```text
Transaction amount is 20.4× the customer's historical average
New device detected
New location detected
Transaction occurred during unusual hours
Large deviation from normal transaction behavior
Transaction amount is 11.7× the merchant's typical transaction amount
```

---

# 🔬 Example: Legitimate Transaction

Example transaction:

```json
{
  "customer_id": "CUST_00100",
  "merchant_id": "MERCH_0051",
  "device_id": "DEV_22950",
  "merchant_category": "food",
  "payment_method": "UPI",
  "location": "Hyderabad",
  "amount": 400,
  "timestamp": "2026-01-26T14:30:00"
}
```

Example RazorGuard response:

```text
Risk Score        : 1
Fraud Probability : 0.8%
Risk Level        : LOW
Decision          : ALLOW
```

Behavioral signals:

```text
Known Device
Known Location
Normal Amount
Normal Transaction Time
No Significant Anomaly
```

---

# 🚨 Example: High-Risk Transaction

Example transaction:

```json
{
  "customer_id": "CUST_00100",
  "merchant_id": "MERCH_0051",
  "device_id": "DEV_NEW_99999",
  "merchant_category": "electronics",
  "payment_method": "UPI",
  "location": "Mumbai",
  "amount": 8500,
  "timestamp": "2026-01-30T02:00:00"
}
```

Example RazorGuard response:

```text
Risk Score        : 100
Fraud Probability : 99.99%
Risk Level        : HIGH
Decision          : BLOCK
```

Detected anomalies:

```text
20.4× customer's historical average
11.7× merchant's typical transaction amount
New device
New location
Unusual transaction time
High amount anomaly
```

---

# 🧠 SHAP Investigation

For a high-risk transaction, RazorGuard provides an explanation similar to:

```text
Feature                    SHAP Impact

is new location             +2.6037
amount ratio               +2.3907
is new device               +1.9966
amount                      +0.6768
customer transaction count  +0.3594
hour                        +0.2188
merchant amount ratio       +0.1767
high amount anomaly         +0.1490
```

Positive SHAP values indicate features pushing the prediction toward fraud.

Negative SHAP values indicate features pushing the prediction away from fraud.

This provides an interpretable view of the model's decision.

---

# 🔌 API

## Health Check

```http
GET /health
```

Example response:

```json
{
  "status": "healthy"
}
```

---

## Root Endpoint

```http
GET /
```

Example:

```json
{
  "service": "RazorGuard",
  "status": "running",
  "version": "1.0.0"
}
```

---

## Risk Scoring

```http
POST /risk/score
```

The endpoint accepts transaction information and returns a complete risk assessment.

Example response:

```json
{
  "risk_score": 100,
  "risk_level": "HIGH",
  "fraud_probability": 0.9999,
  "decision": "BLOCK",
  "threshold": 0.18,
  "reasons": [
    "New device detected",
    "New location detected"
  ],
  "explanation": {
    "available": true,
    "top_factors": []
  },
  "features": {}
}
```

---

# 🧪 API Testing with cURL

Start the backend:

```bash
python -m uvicorn src.api.main:app --reload
```

Then run:

```bash
curl -X POST http://127.0.0.1:8000/risk/score \
-H "Content-Type: application/json" \
-d '{
  "customer_id":"CUST_00100",
  "merchant_id":"MERCH_0051",
  "device_id":"DEV_NEW_99999",
  "merchant_category":"electronics",
  "payment_method":"UPI",
  "location":"Mumbai",
  "amount":8500,
  "timestamp":"2026-01-30T02:00:00"
}'
```

---

# 📚 API Documentation

FastAPI automatically provides interactive API documentation.

After starting the backend, open:

```text
http://127.0.0.1:8000/docs
```

This provides an interactive Swagger UI for testing the RazorGuard API.

---

# 🛠️ Technology Stack

## Backend

- Python
- FastAPI
- Uvicorn
- Pandas
- NumPy

## Machine Learning

- XGBoost
- Scikit-learn

## Explainable AI

- SHAP

## Frontend

- React
- Vite
- JavaScript
- CSS

## Data Processing

- Pandas
- Feature Engineering
- Chronological transaction processing

---

# 📁 Project Structure

```text
razorguard/
│
├── data/
│   ├── synthetic/
│   │   └── transactions.csv
│   │
│   └── processed/
│       └── features.csv
│
├── models/
│   ├── razorguard_xgboost_pipeline.pkl
│   └── risk_config.json
│
├── src/
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── dashboard.py
│   │   └── main.py
│   │
│   ├── data/
│   │   └── generator.py
│   │
│   ├── features/
│   │   └── transaction_features.py
│   │
│   ├── models/
│   │   └── train.py
│   │
│   └── risk/
│       ├── __init__.py
│       ├── explanations.py
│       ├── live_features.py
│       └── risk_engine.py
│
├── frontend/
│   ├── public/
│   │
│   ├── src/
│   │   ├── assets/
│   │   ├── App.css
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   │
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
│
├── models/
│   ├── razorguard_xgboost_pipeline.pkl
│   └── risk_config.json
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/razorguard.git
cd razorguard
```

---

## 2. Create Python Virtual Environment

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

---

## 3. Install Backend Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Backend

From the RazorGuard project root:

```bash
python -m uvicorn src.api.main:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

Health check:

```text
http://127.0.0.1:8000/health
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

---

# ▶️ Run the Frontend

Open another terminal.

Navigate to the frontend:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Vite will provide a local URL, normally:

```text
http://localhost:5173
```

Open that URL in your browser.

---

# 🔄 Retraining the Model

The model can be retrained with:

```bash
python src/models/train.py
```

The training pipeline performs:

```text
1. Load transaction dataset
2. Sort transactions chronologically
3. Build train/validation/test datasets
4. Separate categorical and numerical features
5. Handle class imbalance
6. Train XGBoost
7. Generate validation probabilities
8. Optimize decision threshold
9. Evaluate on held-out test data
10. Save trained model
11. Save risk configuration
```

The trained model is saved to:

```text
models/razorguard_xgboost_pipeline.pkl
```

The risk configuration is saved to:

```text
models/risk_config.json
```

---

# 📊 Data Pipeline

RazorGuard uses a synthetic transaction dataset for development and demonstration.

The pipeline creates behavioral features from transaction history.

For example:

```text
Customer Average Amount
          │
          ▼
Current Transaction Amount
          │
          ▼
Amount Ratio
```

If:

```text
Historical Average = ₹415
Current Transaction = ₹8,500
```

Then:

```text
Amount Ratio ≈ 20.4×
```

This becomes an important behavioral signal for the fraud model.

---

# 🔐 Security

This project currently uses synthetic transaction data.

Do not commit:

```text
.env
API keys
Passwords
Private certificates
Production credentials
Real customer payment information
```

Environment variables should be stored outside source control.

The repository `.gitignore` excludes common local secrets, virtual environments, caches, and dependencies.

---

# 🎯 Why RazorGuard?

Traditional fraud detection systems can rely heavily on static rules:

```text
IF amount > ₹5000
THEN BLOCK
```

This can create excessive false positives because a large transaction isn't automatically fraudulent.

RazorGuard instead evaluates the transaction in context.

For example:

```text
₹8,500 transaction
        +
20.4× customer historical amount
        +
New device
        +
New location
        +
Unusual time
        +
Merchant deviation
        ↓
HIGH RISK
        ↓
BLOCK
```

This behavioral approach provides richer context for fraud decisions.

---

# 💡 Key Differentiator

RazorGuard combines:

```text
Machine Learning
       +
Behavioral Intelligence
       +
Cost-Aware Decisioning
       +
Explainable AI
       +
Real-Time API
       +
Interactive Dashboard
```

The goal is not only to detect fraud, but to make the fraud decision **understandable and actionable**.

---

# 🔮 Future Improvements

Potential future enhancements include:

### Real-Time Streaming

Integrate a transaction stream using technologies such as Kafka or Redis Streams.

### Graph-Based Fraud Detection

Detect relationships between:

```text
Customers
Devices
Merchants
Locations
Transactions
```

to identify coordinated fraud rings.

### Customer Risk Profiles

Maintain continuously updated behavioral profiles for each customer.

### Device Intelligence

Build richer device fingerprints and detect device sharing or account takeover patterns.

### Merchant Risk Profiles

Track merchant-level fraud patterns and dynamically adjust merchant risk.

### Fraud Analyst Workflow

Add investigation queues for:

```text
BLOCK
REVIEW
ESCALATE
RESOLVE
```

### Model Monitoring

Add:

- Model drift detection
- Feature drift monitoring
- Prediction monitoring
- False-positive monitoring
- Model performance tracking

### Continuous Learning

Use confirmed fraud outcomes to retrain and improve the model over time.

---

# 🏆 Buildathon Demo Flow

A simple demonstration flow:

### 1. Show a legitimate transaction

```text
₹400
Hyderabad
Known device
Known location
```

Result:

```text
LOW → ALLOW
```

### 2. Show a suspicious transaction

```text
₹1,800
Higher amount ratio
Unusual behavior
```

Result:

```text
Elevated Risk
```

### 3. Show a fraud transaction

```text
₹8,500
Mumbai
New Device
New Location
02:00 AM
20.4× historical average
```

Result:

```text
HIGH → BLOCK
```

### 4. Open SHAP explanation

Show the judge:

```text
New Location
Amount Ratio
New Device
Amount
```

Then explain:

> RazorGuard doesn't just block the transaction. It explains the behavioral evidence behind the decision.

---

# 🧭 Product Vision

RazorGuard can evolve into a complete payment risk intelligence platform.

```text
                   PAYMENT
                      │
                      ▼
              TRANSACTION ENGINE
                      │
          ┌───────────┼───────────┐
          │           │           │
       Customer     Device     Merchant
       Behavior     Behavior    Behavior
          │           │           │
          └───────────┼───────────┘
                      │
                      ▼
                 AI MODEL
                      │
                      ▼
                RISK ENGINE
                      │
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
      ALLOW         REVIEW        BLOCK
                      │
                      ▼
               FRAUD ANALYST
```

---

# 👨‍💻 Project

## RazorGuard

**AI-Powered Transaction Fraud Detection & Risk Intelligence Platform**

Built using:

```text
Python
XGBoost
SHAP
FastAPI
React
Vite
Pandas
Scikit-learn
```

---

## ⭐ If you find RazorGuard interesting

Star the repository and follow the project as it evolves into a more complete fraud intelligence platform.

---
