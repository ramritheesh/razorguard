from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.risk.risk_engine import score_transaction
from src.api.dashboard import router as dashboard_router


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="RazorGuard Fraud Detection API",
    description=(
        "AI-powered payment risk detection, "
        "fraud scoring and explainable risk intelligence."
    ),
    version="1.0.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# DASHBOARD ROUTER
# ============================================================

app.include_router(
    dashboard_router
)


# ============================================================
# RAW TRANSACTION REQUEST
# ============================================================

class TransactionRequest(BaseModel):

    customer_id: str = Field(
        ...,
        example="CUST_00100"
    )

    merchant_id: str = Field(
        ...,
        example="MERCH_0051"
    )

    device_id: str = Field(
        ...,
        example="DEV_18422"
    )

    merchant_category: str = Field(
        ...,
        example="electronics"
    )

    payment_method: str = Field(
        ...,
        example="UPI"
    )

    location: str = Field(
        ...,
        example="Mumbai"
    )

    amount: float = Field(
        ...,
        gt=0,
        example=8500
    )

    timestamp: str = Field(
        ...,
        example="2026-01-30T22:30:00"
    )


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "service": "RazorGuard",
        "status": "running",
        "version": "1.0.0",
        "model": "XGBoost",
        "explainability": "SHAP",
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "RazorGuard",
        "model": "XGBoost",
    }


# ============================================================
# RISK SCORE
# ============================================================

@app.post("/risk/score")
def calculate_risk(
    transaction: TransactionRequest
):

    # --------------------------------------------------------
    # Convert request to dictionary
    # --------------------------------------------------------

    transaction_data = (
        transaction.model_dump()
    )


    # --------------------------------------------------------
    # Send raw transaction to risk engine
    # --------------------------------------------------------

    result = score_transaction(
        transaction_data
    )


    # --------------------------------------------------------
    # Return result
    # --------------------------------------------------------

    return result