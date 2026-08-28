# ============================================================
# RAZORGUARD RISK ENGINE
# ============================================================
#
# Complete fraud-risk pipeline:
#
# Raw Transaction
#       ↓
# Live Feature Engineering
#       ↓
# XGBoost Model
#       ↓
# Fraud Probability
#       ↓
# SHAP Explanation
#       ↓
# Risk Score / Decision / Reasons
#
# ============================================================

import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_FILE = Path(
    "models/razorguard_xgboost_pipeline.pkl"
)

CONFIG_FILE = Path(
    "models/risk_config.json"
)


# ============================================================
# LOAD MODEL
# ============================================================

print(
    "Loading RazorGuard risk engine..."
)

if not MODEL_FILE.exists():

    raise FileNotFoundError(
        f"Model not found: {MODEL_FILE}"
    )


model = joblib.load(
    MODEL_FILE
)


# ============================================================
# LOAD RISK CONFIG
# ============================================================

if not CONFIG_FILE.exists():

    raise FileNotFoundError(
        f"Risk configuration not found: {CONFIG_FILE}"
    )


with open(
    CONFIG_FILE,
    "r"
) as file:

    config = json.load(file)


THRESHOLD = float(
    config.get(
        "threshold",
        0.18
    )
)


# ============================================================
# SHAP
# ============================================================

try:

    import shap

    SHAP_AVAILABLE = True

    # The actual SHAP explainer is created lazily
    # after we identify the XGBoost model.

    shap_explainer = None

    print(
        "SHAP support enabled."
    )

except ImportError:

    SHAP_AVAILABLE = False

    shap_explainer = None

    print(
        "WARNING: SHAP is not installed."
    )


# ============================================================
# GET FINAL XGBOOST MODEL
# ============================================================

def get_xgboost_model():

    """
    Extract the XGBoost estimator from the sklearn Pipeline.
    """

    # --------------------------------------------------------
    # If the loaded object is a Pipeline
    # --------------------------------------------------------

    if hasattr(
        model,
        "named_steps"
    ):

        steps = list(
            model.named_steps.values()
        )

        # Search backwards for the estimator
        for step in reversed(steps):

            if hasattr(
                step,
                "get_booster"
            ):

                return step

    # --------------------------------------------------------
    # If model itself is XGBoost
    # --------------------------------------------------------

    if hasattr(
        model,
        "get_booster"
    ):

        return model

    return None


# ============================================================
# GET PREPROCESSOR
# ============================================================

def get_preprocessor():

    """
    Find the preprocessing transformer in the pipeline.
    """

    if not hasattr(
        model,
        "named_steps"
    ):

        return None

    for step in model.named_steps.values():

        if hasattr(
            step,
            "transform"
        ) and hasattr(
            step,
            "get_feature_names_out"
        ):

            return step

    return None


# ============================================================
# INITIALIZE SHAP
# ============================================================

if SHAP_AVAILABLE:

    try:

        xgb_model = get_xgboost_model()

        if xgb_model is not None:

            shap_explainer = shap.TreeExplainer(
                xgb_model
            )

            print(
                "SHAP explainer initialized."
            )

        else:

            print(
                "WARNING: XGBoost estimator "
                "could not be found for SHAP."
            )

    except Exception as error:

        shap_explainer = None

        print(
            "WARNING: SHAP initialization failed:"
        )

        print(
            str(error)
        )


# ============================================================
# RISK LEVEL
# ============================================================

def get_risk_level(
    risk_score
):

    if risk_score >= 80:

        return "HIGH"

    elif risk_score >= 50:

        return "MEDIUM"

    else:

        return "LOW"


# ============================================================
# DECISION
# ============================================================

def get_decision(
    probability
):

    """
    Business decision based on the optimized
    probability threshold from risk_config.json.

    Example:
        probability >= 0.18 → BLOCK

    This is better than using an arbitrary
    risk-score threshold because the training
    process optimized the probability threshold.
    """

    if probability >= THRESHOLD:

        return "BLOCK"

    elif probability >= (
        THRESHOLD * 0.50
    ):

        return "REVIEW"

    else:

        return "ALLOW"


# ============================================================
# HUMAN-READABLE REASONS
# ============================================================

def generate_reasons(
    transaction
):

    reasons = []


    # --------------------------------------------------------
    # Amount anomaly
    # --------------------------------------------------------

    amount_ratio = float(
        transaction.get(
            "amount_ratio",
            1
        )
    )

    if amount_ratio >= 3:

        reasons.append(
            f"Transaction amount is "
            f"{amount_ratio:.1f}× the customer's "
            f"historical average"
        )


    # --------------------------------------------------------
    # New device
    # --------------------------------------------------------

    if transaction.get(
        "is_new_device",
        0
    ) == 1:

        reasons.append(
            "New device detected"
        )


    # --------------------------------------------------------
    # New location
    # --------------------------------------------------------

    if transaction.get(
        "is_new_location",
        0
    ) == 1:

        reasons.append(
            "New location detected"
        )


    # --------------------------------------------------------
    # Transaction velocity
    # --------------------------------------------------------

    velocity = int(
        transaction.get(
            "transactions_last_5min",
            0
        )
    )

    if velocity >= 3:

        reasons.append(
            f"High transaction velocity: "
            f"{velocity} transactions "
            f"in the last 5 minutes"
        )


    # --------------------------------------------------------
    # Unusual time
    # --------------------------------------------------------

    if transaction.get(
        "unusual_time",
        0
    ) == 1:

        reasons.append(
            "Transaction occurred "
            "during unusual hours"
        )


    # --------------------------------------------------------
    # Device sharing
    # --------------------------------------------------------

    if transaction.get(
        "device_sharing_risk",
        0
    ) == 1:

        reasons.append(
            "Device is associated with "
            "multiple customers"
        )


    # --------------------------------------------------------
    # High amount anomaly
    # --------------------------------------------------------

    if transaction.get(
        "high_amount_anomaly",
        0
    ) == 1:

        reasons.append(
            "Large deviation from "
            "normal transaction behavior"
        )


    # --------------------------------------------------------
    # High velocity flag
    # --------------------------------------------------------

    if transaction.get(
        "high_velocity",
        0
    ) == 1:

        reasons.append(
            "Unusually high transaction velocity"
        )


    # --------------------------------------------------------
    # Merchant amount anomaly
    # --------------------------------------------------------

    merchant_ratio = float(
        transaction.get(
            "merchant_amount_ratio",
            1
        )
    )

    if merchant_ratio >= 3:

        reasons.append(
            f"Transaction amount is "
            f"{merchant_ratio:.1f}× the merchant's "
            f"typical transaction amount"
        )


    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    if not reasons:

        reasons.append(
            "No major behavioral anomalies detected"
        )


    return reasons


# ============================================================
# SHAP EXPLANATION
# ============================================================

def generate_shap_explanation(
    feature_df
):

    """
    Generate SHAP explanation for one transaction.

    The XGBoost model is inside a sklearn Pipeline,
    therefore we first transform the engineered
    features using the pipeline preprocessor.
    """

    if not SHAP_AVAILABLE:

        return {

            "available": False,

            "top_factors": [],

        }


    if shap_explainer is None:

        return {

            "available": False,

            "top_factors": [],

        }


    try:

        # ----------------------------------------------------
        # Get preprocessing transformer
        # ----------------------------------------------------

        preprocessor = get_preprocessor()


        # ----------------------------------------------------
        # Transform features
        # ----------------------------------------------------

        if preprocessor is not None:

            transformed = (
                preprocessor.transform(
                    feature_df
                )
            )

            # Feature names after preprocessing
            try:

                feature_names = (
                    preprocessor
                    .get_feature_names_out()
                    .tolist()
                )

            except Exception:

                feature_names = [
                    f"feature_{i}"
                    for i in range(
                        transformed.shape[1]
                    )
                ]

        else:

            transformed = feature_df

            feature_names = (
                feature_df.columns.tolist()
            )


        # ----------------------------------------------------
        # SHAP values
        # ----------------------------------------------------

        shap_values = (
            shap_explainer.shap_values(
                transformed
            )
        )


        # ----------------------------------------------------
        # Handle SHAP output formats
        # ----------------------------------------------------

        if isinstance(
            shap_values,
            list
        ):

            shap_values = (
                shap_values[-1]
            )


        shap_values = np.asarray(
            shap_values
        )


        # ----------------------------------------------------
        # Flatten one transaction
        # ----------------------------------------------------

        if shap_values.ndim == 2:

            values = shap_values[0]

        elif shap_values.ndim == 1:

            values = shap_values

        else:

            values = shap_values.flatten()


        # ----------------------------------------------------
        # Match dimensions safely
        # ----------------------------------------------------

        count = min(
            len(values),
            len(feature_names)
        )


        factors = []


        for i in range(count):

            value = float(
                values[i]
            )

            factors.append({

                "feature":
                    clean_feature_name(
                        feature_names[i]
                    ),

                "impact":
                    round(
                        value,
                        4
                    ),

                "importance":
                    round(
                        abs(value),
                        4
                    ),

            })


        # ----------------------------------------------------
        # Sort by absolute impact
        # ----------------------------------------------------

        factors.sort(
            key=lambda x:
                x["importance"],
            reverse=True
        )


        # ----------------------------------------------------
        # Top 8 factors
        # ----------------------------------------------------

        factors = factors[:8]


        return {

            "available": True,

            "top_factors":
                factors,

        }


    except Exception as error:

        print(
            "\nSHAP explanation error:"
        )

        print(
            str(error)
        )


        return {

            "available": False,

            "top_factors": [],

        }


# ============================================================
# CLEAN SHAP FEATURE NAME
# ============================================================

def clean_feature_name(
    name
):

    name = str(
        name
    )


    # Remove sklearn prefixes

    prefixes = [

        "numerical__",

        "categorical__",

        "remainder__",

    ]


    for prefix in prefixes:

        if name.startswith(
            prefix
        ):

            name = name[
                len(prefix):
            ]


    # Convert underscores to spaces

    name = name.replace(
        "_",
        " "
    )


    return name


# ============================================================
# LIVE FEATURE ENGINEERING
# ============================================================

def create_live_features(
    transaction
):

    """
    Convert raw API transaction into
    the exact feature structure expected
    by the trained model.
    """

    from src.risk.live_features import (
        calculate_live_features
    )


    features = (
        calculate_live_features(
            transaction
        )
    )


    # --------------------------------------------------------
    # Handle DataFrame output
    # --------------------------------------------------------

    if isinstance(
        features,
        pd.DataFrame
    ):

        if len(features) == 0:

            raise ValueError(
                "Live feature engine returned "
                "an empty DataFrame."
            )

        return (
            features
            .iloc[0]
            .to_dict()
        )


    # --------------------------------------------------------
    # Handle Series output
    # --------------------------------------------------------

    if isinstance(
        features,
        pd.Series
    ):

        return (
            features
            .to_dict()
        )


    # --------------------------------------------------------
    # Handle dictionary output
    # --------------------------------------------------------

    if isinstance(
        features,
        dict
    ):

        return features


    raise TypeError(
        "calculate_live_features() must "
        "return a dictionary, Series or DataFrame."
    )


# ============================================================
# SCORE TRANSACTION
# ============================================================

def score_transaction(
    transaction
):

    """
    Main RazorGuard scoring function.

    Input:
        Raw transaction.

    Output:
        Risk score, decision, reasons,
        SHAP explanation and features.
    """

    # ========================================================
    # STEP 1 — LIVE FEATURE ENGINEERING
    # ========================================================

    features = create_live_features(
        transaction
    )


    # ========================================================
    # STEP 2 — DATAFRAME
    # ========================================================

    transaction_df = pd.DataFrame(
        [features]
    )


    # ========================================================
    # STEP 3 — MODEL PREDICTION
    # ========================================================

    probability = float(
        model.predict_proba(
            transaction_df
        )[0][1]
    )


    # Keep probability valid

    probability = max(
        0.0,
        min(
            1.0,
            probability
        )
    )


    # ========================================================
    # STEP 4 — RISK SCORE
    # ========================================================

    risk_score = round(
        probability * 100
    )


    risk_score = max(
        0,
        min(
            100,
            risk_score
        )
    )


    # ========================================================
    # STEP 5 — RISK LEVEL
    # ========================================================

    risk_level = get_risk_level(
        risk_score
    )


    # ========================================================
    # STEP 6 — DECISION
    # ========================================================

    decision = get_decision(
        probability
    )


    # ========================================================
    # STEP 7 — REASONS
    # ========================================================

    reasons = generate_reasons(
        features
    )


    # ========================================================
    # STEP 8 — SHAP
    # ========================================================

    explanation = (
        generate_shap_explanation(
            transaction_df
        )
    )


    # ========================================================
    # STEP 9 — RESPONSE
    # ========================================================

    return {

        "risk_score":
            risk_score,

        "risk_level":
            risk_level,

        "fraud_probability":
            round(
                probability,
                4
            ),

        "decision":
            decision,

        "threshold":
            THRESHOLD,

        "reasons":
            reasons,

        "explanation":
            explanation,

        "features":
            features,

    }


# ============================================================
# TEST TRANSACTION
# ============================================================

if __name__ == "__main__":

    example_transaction = {

        "customer_id":
            "CUST_00100",

        "merchant_id":
            "MERCH_0051",

        "device_id":
            "DEV_18422",

        "merchant_category":
            "electronics",

        "payment_method":
            "UPI",

        "location":
            "Mumbai",

        "amount":
            8500,

        "timestamp":
            "2026-01-30T22:30:00",

    }


    try:

        result = score_transaction(
            example_transaction
        )


        print(
            "\n"
            + "=" * 60
        )

        print(
            "RAZORGUARD RISK ENGINE"
        )

        print(
            "=" * 60
        )


        print(
            json.dumps(
                result,
                indent=4,
                default=str
            )
        )


        print(
            "=" * 60
        )


    except Exception as error:

        print(
            "\n"
            + "=" * 60
        )

        print(
            "RAZORGUARD ERROR"
        )

        print(
            "=" * 60
        )

        print(
            str(error)
        )

        print(
            "=" * 60
        )

        raise