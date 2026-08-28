import joblib
import pandas as pd
import numpy as np
import shap

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_FILE = Path(
    "models/razorguard_xgboost_pipeline.pkl"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading RazorGuard model...")

model = joblib.load(
    MODEL_FILE
)


# ============================================================
# GET XGBOOST MODEL
# ============================================================

preprocessor = model.named_steps[
    "preprocessor"
]

xgb_model = model.named_steps[
    "classifier"
]


# ============================================================
# CREATE SHAP EXPLAINER
# ============================================================

explainer = shap.TreeExplainer(
    xgb_model
)


# ============================================================
# EXAMPLE TRANSACTION
# ============================================================

example = pd.DataFrame([{

    "merchant_category":
        "electronics",

    "payment_method":
        "UPI",

    "location":
        "Mumbai",

    "amount":
        8500,

    "hour":
        2,

    "day_of_week":
        2,

    "is_weekend":
        0,

    "is_night":
        1,

    "customer_transaction_count":
        8,

    "customer_avg_amount":
        600,

    "amount_ratio":
        14.1,

    "device_transaction_count":
        1,

    "previous_device_customer_count":
        0,

    "device_customer_count":
        0,

    "merchant_transaction_count":
        120,

    "merchant_avg_amount":
        750,

    "merchant_amount_ratio":
        11.3,

    "transactions_last_5min":
        6,

    "transactions_last_1h":
        9,

    "transactions_last_24h":
        15,

    "is_new_device":
        1,

    "is_new_location":
        1,

    "high_amount_anomaly":
        1,

    "high_velocity":
        1,

    "device_sharing_risk":
        0,

    "unusual_time":
        1,
}])


# ============================================================
# TRANSFORM FEATURES
# ============================================================

transformed_example = (
    preprocessor
    .transform(example)
)


# ============================================================
# SHAP VALUES
# ============================================================

shap_values = explainer(
    transformed_example
)


values = (
    shap_values.values[0]
)


# ============================================================
# FEATURE NAMES
# ============================================================

feature_names = (
    preprocessor
    .get_feature_names_out()
)


# ============================================================
# CREATE EXPLANATION TABLE
# ============================================================

explanation = pd.DataFrame({

    "feature":
        feature_names,

    "shap_value":
        values,

})


# ============================================================
# SORT BY IMPORTANCE
# ============================================================

explanation["importance"] = (
    explanation["shap_value"]
    .abs()
)


explanation = (
    explanation
    .sort_values(
        "importance",
        ascending=False
    )
)


# ============================================================
# PRINT TOP FEATURES
# ============================================================

print("\n" + "=" * 60)

print(
    "RAZORGUARD SHAP EXPLANATION"
)

print("=" * 60)


print(
    "\nTop risk factors:"
)


print(
    explanation
    .head(10)
    .to_string(
        index=False
    )
)


# ============================================================
# PREDICTION
# ============================================================

probability = (
    model
    .predict_proba(
        example
    )[0][1]
)


print(
    f"\nFraud probability: "
    f"{probability:.4f}"
)


print("=" * 60)