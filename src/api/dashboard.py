# ============================================================
# RAZORGUARD DASHBOARD API
# ============================================================

from pathlib import Path

import pandas as pd

from fastapi import APIRouter, HTTPException


# ============================================================
# ROUTER
# ============================================================

router = APIRouter(
    prefix="/dashboard",
    tags=["Dashboard"],
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

SYNTHETIC_FILE = (
    DATA_DIR /
    "synthetic" /
    "transactions.csv"
)

FEATURES_FILE = (
    DATA_DIR /
    "processed" /
    "features.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_dashboard_data():

    """
    Dashboard statistics should come from the original
    transaction dataset because it contains:

    - transaction_id
    - timestamp
    - merchant_id
    - customer_id
    - fraud_pattern
    - is_fraud
    - amount

    The ML feature dataset is used by the model, not by
    the dashboard statistics.
    """

    if SYNTHETIC_FILE.exists():

        df = pd.read_csv(
            SYNTHETIC_FILE
        )

    elif FEATURES_FILE.exists():

        df = pd.read_csv(
            FEATURES_FILE
        )

    else:

        raise FileNotFoundError(
            "RazorGuard dataset not found. "
            "Expected data/synthetic/transactions.csv"
        )


    # --------------------------------------------------------
    # Normalize column names
    # --------------------------------------------------------

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]


    # --------------------------------------------------------
    # Ensure fraud column exists
    # --------------------------------------------------------

    if "is_fraud" not in df.columns:

        raise ValueError(
            "Dataset is missing required column: is_fraud"
        )


    # --------------------------------------------------------
    # Normalize fraud values
    # --------------------------------------------------------

    df["is_fraud"] = pd.to_numeric(
        df["is_fraud"],
        errors="coerce"
    ).fillna(0).astype(int)


    # --------------------------------------------------------
    # Normalize amount
    # --------------------------------------------------------

    if "amount" in df.columns:

        df["amount"] = pd.to_numeric(
            df["amount"],
            errors="coerce"
        ).fillna(0)

    else:

        df["amount"] = 0.0


    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    if "timestamp" in df.columns:

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )


    return df


# ============================================================
# HEALTH
# ============================================================

@router.get("/health")
def dashboard_health():

    return {
        "status": "healthy",
        "service": "RazorGuard Dashboard API",
    }


# ============================================================
# OVERVIEW
# ============================================================

@router.get("/overview")
def dashboard_overview():

    try:

        df = load_dashboard_data()


        total_transactions = int(
            len(df)
        )


        fraud_transactions = int(
            df["is_fraud"].sum()
        )


        total_amount = float(
            df["amount"].sum()
        )


        fraud_amount = float(
            df.loc[
                df["is_fraud"] == 1,
                "amount"
            ].sum()
        )


        if total_transactions > 0:

            fraud_rate = round(
                (
                    fraud_transactions /
                    total_transactions
                ) * 100,
                2
            )

        else:

            fraud_rate = 0.0


        return {

            "total_transactions":
                total_transactions,

            "fraud_transactions":
                fraud_transactions,

            "fraud_rate":
                fraud_rate,

            "total_amount":
                round(
                    total_amount,
                    2
                ),

            "fraud_amount":
                round(
                    fraud_amount,
                    2
                ),

        }


    except Exception as error:

        print(
            "Dashboard overview error:",
            error
        )

        raise HTTPException(

            status_code=500,

            detail=str(error)

        )


# ============================================================
# FRAUD PATTERNS
# ============================================================

@router.get("/fraud-patterns")
def fraud_patterns():

    try:

        df = load_dashboard_data()


        # ----------------------------------------------------
        # If fraud_pattern exists, use the actual labels
        # ----------------------------------------------------

        if "fraud_pattern" in df.columns:

            fraud_df = df[
                df["is_fraud"] == 1
            ]


            pattern_counts = (
                fraud_df[
                    "fraud_pattern"
                ]
                .fillna("unknown")
                .astype(str)
                .value_counts()
                .to_dict()
            )


        else:

            # ------------------------------------------------
            # Fallback if the dataset does not contain
            # fraud_pattern.
            # ------------------------------------------------

            pattern_counts = {

                "fraud":
                    int(
                        df["is_fraud"].sum()
                    )

            }


        return pattern_counts


    except Exception as error:

        print(
            "Fraud pattern error:",
            error
        )

        raise HTTPException(

            status_code=500,

            detail=str(error)

        )


# ============================================================
# RECENT FRAUD
# ============================================================

@router.get("/recent-fraud")
def recent_fraud(
    limit: int = 10
):

    try:

        df = load_dashboard_data()


        # ----------------------------------------------------
        # Only fraud transactions
        # ----------------------------------------------------

        fraud_df = df[
            df["is_fraud"] == 1
        ].copy()


        # ----------------------------------------------------
        # Sort by timestamp if available
        # ----------------------------------------------------

        if "timestamp" in fraud_df.columns:

            fraud_df = fraud_df.sort_values(
                "timestamp",
                ascending=False
            )


        # ----------------------------------------------------
        # Limit
        # ----------------------------------------------------

        fraud_df = fraud_df.head(
            max(1, min(limit, 100))
        )


        results = []


        for _, row in fraud_df.iterrows():

            transaction = {}


            # ------------------------------------------------
            # Transaction ID
            # ------------------------------------------------

            if "transaction_id" in df.columns:

                transaction["transaction_id"] = str(
                    row["transaction_id"]
                )

            else:

                transaction["transaction_id"] = (
                    f"FRAUD_{len(results) + 1:05d}"
                )


            # ------------------------------------------------
            # Timestamp
            # ------------------------------------------------

            if "timestamp" in df.columns:

                timestamp = row["timestamp"]


                if pd.notna(timestamp):

                    transaction["timestamp"] = (
                        timestamp.isoformat()
                    )

                else:

                    transaction["timestamp"] = None

            else:

                transaction["timestamp"] = None


            # ------------------------------------------------
            # Amount
            # ------------------------------------------------

            transaction["amount"] = round(
                float(
                    row.get(
                        "amount",
                        0
                    )
                ),
                2
            )


            # ------------------------------------------------
            # Customer
            # ------------------------------------------------

            transaction["customer_id"] = str(
                row.get(
                    "customer_id",
                    "UNKNOWN"
                )
            )


            # ------------------------------------------------
            # Merchant
            # ------------------------------------------------

            transaction["merchant_id"] = str(
                row.get(
                    "merchant_id",
                    "UNKNOWN"
                )
            )


            # ------------------------------------------------
            # Location
            # ------------------------------------------------

            transaction["location"] = str(
                row.get(
                    "location",
                    "UNKNOWN"
                )
            )


            # ------------------------------------------------
            # Fraud pattern
            # ------------------------------------------------

            transaction["fraud_pattern"] = str(
                row.get(
                    "fraud_pattern",
                    "unknown"
                )
            )


            results.append(
                transaction
            )


        return results


    except Exception as error:

        print(
            "Recent fraud error:",
            error
        )

        raise HTTPException(

            status_code=500,

            detail=str(error)

        )


# ============================================================
# TRANSACTION SUMMARY
# ============================================================

@router.get("/summary")
def transaction_summary():

    try:

        df = load_dashboard_data()


        summary = {

            "total_transactions":
                int(len(df)),

            "fraud_transactions":
                int(
                    df["is_fraud"].sum()
                ),

            "legitimate_transactions":
                int(
                    (df["is_fraud"] == 0).sum()
                ),

            "total_amount":
                round(
                    float(
                        df["amount"].sum()
                    ),
                    2
                ),

            "fraud_amount":
                round(
                    float(
                        df.loc[
                            df["is_fraud"] == 1,
                            "amount"
                        ].sum()
                    ),
                    2
                ),

            "average_transaction":
                round(
                    float(
                        df["amount"].mean()
                    ),
                    2
                ),

        }


        return summary


    except Exception as error:

        print(
            "Transaction summary error:",
            error
        )

        raise HTTPException(

            status_code=500,

            detail=str(error)

        )