import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/synthetic/transactions.csv"
)

OUTPUT_DIR = Path(
    "data/processed"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "features.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading transaction data...")

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["timestamp"]
)


# ============================================================
# SORT CHRONOLOGICALLY
# ============================================================

# Very important:
# All historical features must be calculated
# after sorting transactions by time.

df = df.sort_values(
    "timestamp"
).reset_index(drop=True)


# ============================================================
# BASIC TIME FEATURES
# ============================================================

print("Creating time features...")

df["hour"] = (
    df["timestamp"].dt.hour
)

df["day_of_week"] = (
    df["timestamp"].dt.dayofweek
)

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

df["is_night"] = (
    (df["hour"] >= 0)
    & (df["hour"] <= 5)
).astype(int)


# ============================================================
# CUSTOMER BEHAVIOR
# ============================================================

print(
    "Creating customer behavior features..."
)


# ------------------------------------------------------------
# Number of PREVIOUS transactions
# ------------------------------------------------------------

df["customer_transaction_count"] = (
    df.groupby("customer_id")
    .cumcount()
)


# ------------------------------------------------------------
# Previous customer average amount
# ------------------------------------------------------------

# shift(1) is critical.
#
# It means:
#
# Current transaction
#       ↓
# NOT included in average
#
# Only previous transactions are used.

df["customer_avg_amount"] = (
    df.groupby("customer_id")["amount"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)


# ------------------------------------------------------------
# Fill missing customer history
# ------------------------------------------------------------

global_avg = df["amount"].mean()

df["customer_avg_amount"] = (
    df["customer_avg_amount"]
    .fillna(global_avg)
)


# ------------------------------------------------------------
# Amount compared with customer's history
# ------------------------------------------------------------

df["amount_ratio"] = (
    df["amount"]
    / (
        df["customer_avg_amount"]
        + 1
    )
)


# ============================================================
# DEVICE BEHAVIOR
# ============================================================

print(
    "Creating device features..."
)


# ------------------------------------------------------------
# Previous transactions from device
# ------------------------------------------------------------

df["device_transaction_count"] = (
    df.groupby("device_id")
    .cumcount()
)


# ------------------------------------------------------------
# Device sharing risk
# ------------------------------------------------------------

# We will calculate the number of customers
# associated with each device using historical
# transactions only.

df["previous_device_customer_count"] = 0

device_customers = {}


for index, row in df.iterrows():

    device = row["device_id"]

    customer = row["customer_id"]

    previous_customers = (
        device_customers
        .get(device, set())
    )

    df.loc[
        index,
        "previous_device_customer_count"
    ] = len(previous_customers)

    # Add current customer AFTER calculating
    # the historical value.
    previous_customers.add(customer)

    device_customers[device] = (
        previous_customers
    )


df["device_customer_count"] = (
    df["previous_device_customer_count"]
)


# ============================================================
# MERCHANT BEHAVIOR
# ============================================================

print(
    "Creating merchant behavior features..."
)


# ------------------------------------------------------------
# Previous merchant transaction count
# ------------------------------------------------------------

df["merchant_transaction_count"] = (
    df.groupby("merchant_id")
    .cumcount()
)


# ------------------------------------------------------------
# Previous merchant average amount
# ------------------------------------------------------------

df["merchant_avg_amount"] = (
    df.groupby("merchant_id")["amount"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)


# ------------------------------------------------------------
# Fill missing merchant history
# ------------------------------------------------------------

df["merchant_avg_amount"] = (
    df["merchant_avg_amount"]
    .fillna(global_avg)
)


# ------------------------------------------------------------
# Amount compared with merchant behavior
# ------------------------------------------------------------

df["merchant_amount_ratio"] = (
    df["amount"]
    / (
        df["merchant_avg_amount"]
        + 1
    )
)


# ============================================================
# TRANSACTION VELOCITY
# ============================================================

print(
    "Creating transaction velocity features..."
)


def calculate_customer_velocity(
    dataframe,
    window_minutes
):
    """
    Calculate the number of PREVIOUS
    transactions made by the same customer
    within a time window.

    Example:

    Current transaction = 10:10

    window = 5 minutes

    Count transactions from:

    10:05 → 10:09

    Current transaction itself is NOT counted.
    """

    timestamps = (
        dataframe["timestamp"]
        .astype("int64")
        .to_numpy()
    )

    customers = (
        dataframe["customer_id"]
        .to_numpy()
    )

    result = np.zeros(
        len(dataframe),
        dtype=np.int32
    )

    customer_history = {}

    window_ns = (
        window_minutes
        * 60
        * 1_000_000_000
    )

    for i in range(
        len(dataframe)
    ):

        customer = customers[i]

        current_time = timestamps[i]

        if customer not in customer_history:

            customer_history[customer] = []

        history = customer_history[
            customer
        ]

        # Remove transactions outside
        # the requested time window.

        cutoff = (
            current_time
            - window_ns
        )

        while (
            history
            and history[0] < cutoff
        ):

            history.pop(0)

        # Number of previous transactions
        # in the window.

        result[i] = len(history)

        # Add current transaction AFTER
        # calculating the feature.

        history.append(
            current_time
        )

    return result


# ------------------------------------------------------------
# 5-minute velocity
# ------------------------------------------------------------

df["transactions_last_5min"] = (
    calculate_customer_velocity(
        df,
        5
    )
)


# ------------------------------------------------------------
# 1-hour velocity
# ------------------------------------------------------------

df["transactions_last_1h"] = (
    calculate_customer_velocity(
        df,
        60
    )
)


# ------------------------------------------------------------
# 24-hour velocity
# ------------------------------------------------------------

df["transactions_last_24h"] = (
    calculate_customer_velocity(
        df,
        24 * 60
    )
)


# ============================================================
# NEW DEVICE / LOCATION
# ============================================================

print(
    "Creating novelty features..."
)


# ------------------------------------------------------------
# Historical customer devices
# ------------------------------------------------------------

df["is_new_device"] = 0

df["is_new_location"] = 0


customer_devices = {}

customer_locations = {}


for index, row in df.iterrows():

    customer = row["customer_id"]

    device = row["device_id"]

    location = row["location"]


    # ========================================================
    # DEVICE
    # ========================================================

    known_devices = (
        customer_devices
        .get(customer, set())
    )

    if len(known_devices) > 0:

        if device not in known_devices:

            df.loc[
                index,
                "is_new_device"
            ] = 1

    # First transaction is not considered
    # a new-device anomaly.

    known_devices.add(device)

    customer_devices[customer] = (
        known_devices
    )


    # ========================================================
    # LOCATION
    # ========================================================

    known_locations = (
        customer_locations
        .get(customer, set())
    )

    if len(known_locations) > 0:

        if location not in known_locations:

            df.loc[
                index,
                "is_new_location"
            ] = 1

    known_locations.add(location)

    customer_locations[customer] = (
        known_locations
    )


# ============================================================
# BEHAVIORAL RISK SIGNALS
# ============================================================

print(
    "Creating behavioral risk signals..."
)


# ------------------------------------------------------------
# High amount anomaly
# ------------------------------------------------------------

df["high_amount_anomaly"] = (
    df["amount_ratio"] >= 3
).astype(int)


# ------------------------------------------------------------
# High velocity
# ------------------------------------------------------------

df["high_velocity"] = (
    df["transactions_last_1h"] >= 5
).astype(int)


# ------------------------------------------------------------
# Device sharing
# ------------------------------------------------------------

df["device_sharing_risk"] = (
    df["device_customer_count"] >= 3
).astype(int)


# ------------------------------------------------------------
# Unusual time
# ------------------------------------------------------------

df["unusual_time"] = (
    df["is_night"] == 1
).astype(int)


# ============================================================
# CLEANUP
# ============================================================

# These columns are NOT model features:
#
# transaction_id:
#     Just an identifier.
#
# fraud_pattern:
#     Describes how synthetic fraud was generated.
#     Including it would leak the answer.
#
# timestamp:
#     We KEEP it temporarily because train.py
#     uses it for chronological splitting.
#
# It will be removed before model training.

columns_to_remove = [
    "transaction_id",
    "fraud_pattern",
]

df = df.drop(
    columns=columns_to_remove
)


# ============================================================
# SAVE
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)

print(
    "FEATURE ENGINEERING COMPLETE"
)

print("=" * 60)

print(
    f"\nRows: {len(df):,}"
)

print(
    f"Columns: {len(df.columns)}"
)

print("\nFeature columns:")

for column in df.columns:

    print(
        f"  - {column}"
    )

print(
    f"\nFraud rate: "
    f"{df['is_fraud'].mean() * 100:.2f}%"
)

print(
    f"\nSaved to: "
    f"{OUTPUT_FILE}"
)

print("=" * 60)