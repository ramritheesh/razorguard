import pandas as pd
import numpy as np

from pathlib import Path
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = Path(
    "data/synthetic/transactions.csv"
)


# ============================================================
# FEATURE COLUMNS
# ============================================================

MODEL_FEATURES = [

    "merchant_category",
    "payment_method",
    "location",

    "amount",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_night",

    "customer_transaction_count",
    "customer_avg_amount",
    "amount_ratio",

    "device_transaction_count",
    "previous_device_customer_count",
    "device_customer_count",

    "merchant_transaction_count",
    "merchant_avg_amount",
    "merchant_amount_ratio",

    "transactions_last_5min",
    "transactions_last_1h",
    "transactions_last_24h",

    "is_new_device",
    "is_new_location",

    "high_amount_anomaly",
    "high_velocity",
    "device_sharing_risk",
    "unusual_time",
]


# ============================================================
# LOAD HISTORICAL TRANSACTIONS
# ============================================================

def load_history():

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["timestamp"]
    )

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    return df


# ============================================================
# FIND PREVIOUS CUSTOMER TRANSACTIONS
# ============================================================

def get_customer_history(
    df,
    customer_id,
    timestamp
):

    history = df[
        (df["customer_id"] == customer_id)
        & (df["timestamp"] < timestamp)
    ]

    return history


# ============================================================
# FIND PREVIOUS DEVICE TRANSACTIONS
# ============================================================

def get_device_history(
    df,
    device_id,
    timestamp
):

    history = df[
        (df["device_id"] == device_id)
        & (df["timestamp"] < timestamp)
    ]

    return history


# ============================================================
# FIND PREVIOUS MERCHANT TRANSACTIONS
# ============================================================

def get_merchant_history(
    df,
    merchant_id,
    timestamp
):

    history = df[
        (df["merchant_id"] == merchant_id)
        & (df["timestamp"] < timestamp)
    ]

    return history


# ============================================================
# CALCULATE VELOCITY
# ============================================================

def calculate_velocity(
    customer_history,
    timestamp,
    minutes
):

    cutoff = (
        timestamp
        - pd.Timedelta(
            minutes=minutes
        )
    )

    recent = customer_history[
        customer_history["timestamp"] >= cutoff
    ]

    return len(recent)


# ============================================================
# CALCULATE LIVE FEATURES
# ============================================================

def calculate_live_features(
    transaction
):

    # --------------------------------------------------------
    # Load historical data
    # --------------------------------------------------------

    df = load_history()


    # --------------------------------------------------------
    # Transaction timestamp
    # --------------------------------------------------------

    timestamp = transaction.get(
        "timestamp"
    )

    if timestamp is None:

        timestamp = pd.Timestamp.now()

    else:

        timestamp = pd.Timestamp(
            timestamp
        )


    # --------------------------------------------------------
    # Extract transaction fields
    # --------------------------------------------------------

    customer_id = transaction[
        "customer_id"
    ]

    merchant_id = transaction[
        "merchant_id"
    ]

    device_id = transaction[
        "device_id"
    ]

    location = transaction[
        "location"
    ]

    amount = float(
        transaction["amount"]
    )


    # ========================================================
    # CUSTOMER HISTORY
    # ========================================================

    customer_history = (
        get_customer_history(
            df,
            customer_id,
            timestamp
        )
    )


    customer_transaction_count = (
        len(customer_history)
    )


    if customer_transaction_count > 0:

        customer_avg_amount = float(
            customer_history["amount"].mean()
        )

    else:

        customer_avg_amount = float(
            df["amount"].mean()
        )


    amount_ratio = (
        amount
        / (
            customer_avg_amount
            + 1
        )
    )


    # ========================================================
    # DEVICE HISTORY
    # ========================================================

    device_history = (
        get_device_history(
            df,
            device_id,
            timestamp
        )
    )


    device_transaction_count = (
        len(device_history)
    )


    previous_device_customers = (
        device_history[
            "customer_id"
        ]
        .nunique()
    )


    previous_device_customer_count = (
        previous_device_customers
    )


    device_customer_count = (
        previous_device_customers
    )


    # ========================================================
    # MERCHANT HISTORY
    # ========================================================

    merchant_history = (
        get_merchant_history(
            df,
            merchant_id,
            timestamp
        )
    )


    merchant_transaction_count = (
        len(merchant_history)
    )


    if merchant_transaction_count > 0:

        merchant_avg_amount = float(
            merchant_history["amount"].mean()
        )

    else:

        merchant_avg_amount = float(
            df["amount"].mean()
        )


    merchant_amount_ratio = (
        amount
        / (
            merchant_avg_amount
            + 1
        )
    )


    # ========================================================
    # VELOCITY
    # ========================================================

    transactions_last_5min = (
        calculate_velocity(
            customer_history,
            timestamp,
            5
        )
    )


    transactions_last_1h = (
        calculate_velocity(
            customer_history,
            timestamp,
            60
        )
    )


    transactions_last_24h = (
        calculate_velocity(
            customer_history,
            timestamp,
            24 * 60
        )
    )


    # ========================================================
    # NEW DEVICE
    # ========================================================

    known_devices = set(
        customer_history[
            "device_id"
        ].dropna()
    )


    if len(known_devices) == 0:

        is_new_device = 0

    else:

        is_new_device = int(
            device_id
            not in known_devices
        )


    # ========================================================
    # NEW LOCATION
    # ========================================================

    known_locations = set(
        customer_history[
            "location"
        ].dropna()
    )


    if len(known_locations) == 0:

        is_new_location = 0

    else:

        is_new_location = int(
            location
            not in known_locations
        )


    # ========================================================
    # TIME FEATURES
    # ========================================================

    hour = timestamp.hour

    day_of_week = (
        timestamp.dayofweek
    )

    is_weekend = int(
        day_of_week >= 5
    )

    is_night = int(
        0 <= hour <= 5
    )


    # ========================================================
    # BEHAVIORAL SIGNALS
    # ========================================================

    high_amount_anomaly = int(
        amount_ratio >= 3
    )


    high_velocity = int(
        transactions_last_1h >= 5
    )


    device_sharing_risk = int(
        device_customer_count >= 3
    )


    unusual_time = int(
        is_night == 1
    )


    # ========================================================
    # BUILD FEATURE VECTOR
    # ========================================================

    features = {

        "merchant_category":
            transaction[
                "merchant_category"
            ],

        "payment_method":
            transaction[
                "payment_method"
            ],

        "location":
            location,


        "amount":
            amount,

        "hour":
            hour,

        "day_of_week":
            day_of_week,

        "is_weekend":
            is_weekend,

        "is_night":
            is_night,


        "customer_transaction_count":
            customer_transaction_count,

        "customer_avg_amount":
            customer_avg_amount,

        "amount_ratio":
            amount_ratio,


        "device_transaction_count":
            device_transaction_count,

        "previous_device_customer_count":
            previous_device_customer_count,

        "device_customer_count":
            device_customer_count,


        "merchant_transaction_count":
            merchant_transaction_count,

        "merchant_avg_amount":
            merchant_avg_amount,

        "merchant_amount_ratio":
            merchant_amount_ratio,


        "transactions_last_5min":
            transactions_last_5min,

        "transactions_last_1h":
            transactions_last_1h,

        "transactions_last_24h":
            transactions_last_24h,


        "is_new_device":
            is_new_device,

        "is_new_location":
            is_new_location,


        "high_amount_anomaly":
            high_amount_anomaly,

        "high_velocity":
            high_velocity,

        "device_sharing_risk":
            device_sharing_risk,

        "unusual_time":
            unusual_time,
    }


    return features


# ============================================================
# TEST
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
            datetime.now(),
    }


    features = calculate_live_features(
        example_transaction
    )


    print("\n" + "=" * 60)

    print(
        "RAZORGUARD LIVE FEATURE ENGINE"
    )

    print("=" * 60)


    for name, value in features.items():

        print(
            f"{name:<40} {value}"
        )


    print("=" * 60)