import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

NUM_TRANSACTIONS = 10_000
NUM_CUSTOMERS = 2_000
NUM_MERCHANTS = 100

TARGET_FRAUD_RATE = 0.03

RANDOM_SEED = 42

OUTPUT_DIR = Path("data/synthetic")
OUTPUT_FILE = OUTPUT_DIR / "transactions.csv"

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# MASTER DATA
# ============================================================

LOCATIONS = [
    "Mumbai",
    "Delhi",
    "Bangalore",
    "Hyderabad",
    "Chennai",
    "Pune",
    "Kolkata",
    "Ahmedabad",
]

PAYMENT_METHODS = [
    "UPI",
    "Card",
    "NetBanking",
    "Wallet",
]

MERCHANT_CATEGORIES = [
    "ecommerce",
    "food",
    "travel",
    "electronics",
    "fashion",
    "services",
]


# ============================================================
# CREATE CUSTOMER PROFILES
# ============================================================

def create_customers():
    customers = []

    for i in range(NUM_CUSTOMERS):
        customers.append({
            "customer_id": f"CUST_{i:05d}",

            "avg_amount": rng.lognormal(
                mean=6.0,
                sigma=0.7
            ),

            "location": rng.choice(
                LOCATIONS
            ),

            "device_id": (
                f"DEV_{rng.integers(10000, 99999)}"
            ),
        })

    return pd.DataFrame(customers)


# ============================================================
# CREATE MERCHANT PROFILES
# ============================================================

def create_merchants():
    merchants = []

    for i in range(NUM_MERCHANTS):
        merchants.append({
            "merchant_id": f"MERCH_{i:04d}",

            "merchant_category": rng.choice(
                MERCHANT_CATEGORIES
            ),
        })

    return pd.DataFrame(merchants)


# ============================================================
# GENERATE NORMAL TRANSACTIONS
# ============================================================

def generate_normal_transactions(
    customers_df,
    merchants_df
):

    transactions = []

    start_date = pd.Timestamp(
        "2026-01-01"
    )

    for i in range(NUM_TRANSACTIONS):

        # ----------------------------------------------------
        # Select customer
        # ----------------------------------------------------

        customer = customers_df.iloc[
            rng.integers(
                0,
                NUM_CUSTOMERS
            )
        ]

        # ----------------------------------------------------
        # Select merchant
        # ----------------------------------------------------

        merchant = merchants_df.iloc[
            rng.integers(
                0,
                NUM_MERCHANTS
            )
        ]

        # ----------------------------------------------------
        # Generate timestamp
        # ----------------------------------------------------

        random_minutes = rng.integers(
            0,
            30 * 24 * 60
        )

        timestamp = (
            start_date
            + pd.Timedelta(
                minutes=int(
                    random_minutes
                )
            )
        )

        # ----------------------------------------------------
        # Generate normal amount
        # ----------------------------------------------------

        amount = max(
            10,

            rng.normal(
                customer["avg_amount"],
                customer["avg_amount"] * 0.25
            )
        )

        # ----------------------------------------------------
        # Create transaction
        # ----------------------------------------------------

        transactions.append({

            "transaction_id":
                f"TXN_{i:07d}",

            "timestamp":
                timestamp,

            "merchant_id":
                merchant["merchant_id"],

            "merchant_category":
                merchant["merchant_category"],

            "customer_id":
                customer["customer_id"],

            "amount":
                round(
                    amount,
                    2
                ),

            "payment_method":
                rng.choice(
                    PAYMENT_METHODS,
                    p=[
                        0.55,
                        0.25,
                        0.15,
                        0.05
                    ]
                ),

            "device_id":
                customer["device_id"],

            "location":
                customer["location"],

            "is_fraud":
                0,

            "fraud_pattern":
                "none",
        })

    return pd.DataFrame(
        transactions
    )


# ============================================================
# SELECT FRAUD TRANSACTIONS
# ============================================================

def select_fraud_transactions(
    df
):

    fraud_count = int(
        NUM_TRANSACTIONS
        * TARGET_FRAUD_RATE
    )

    fraud_indices = rng.choice(
        df.index,
        size=fraud_count,
        replace=False
    )

    fraud_patterns = rng.choice(
        [
            "amount_anomaly",
            "velocity_anomaly",
            "new_device",
            "location_anomaly",
            "time_anomaly",
            "combined_anomaly",
        ],
        size=fraud_count
    )

    return fraud_indices, fraud_patterns


# ============================================================
# GET CUSTOMER
# ============================================================

def get_customer(
    customers_df,
    customer_id
):

    customer = customers_df[
        customers_df["customer_id"]
        == customer_id
    ]

    return customer.iloc[0]


# ============================================================
# AMOUNT ANOMALY
# ============================================================

def inject_amount_anomaly(
    df,
    index,
    customer
):

    df.loc[
        index,
        "amount"
    ] = round(
        customer["avg_amount"]
        * rng.uniform(
            5,
            12
        ),
        2
    )


# ============================================================
# VELOCITY ANOMALY
# ============================================================

def inject_velocity_anomaly(
    df,
    index,
    customer
):

    customer_id = customer[
        "customer_id"
    ]

    base_time = df.loc[
        index,
        "timestamp"
    ]

    # Keep transaction amount relatively normal.
    df.loc[
        index,
        "amount"
    ] = round(
        customer["avg_amount"]
        * rng.uniform(
            0.8,
            1.5
        ),
        2
    )

    # Find other transactions from same customer.
    candidate_indices = df.index[
        (
            df["customer_id"]
            == customer_id
        )
        &
        (
            df.index
            != index
        )
    ]

    # We need at least 3 other transactions.
    if len(candidate_indices) >= 3:

        cluster_indices = rng.choice(
            candidate_indices,
            size=3,
            replace=False
        )

        # Move three existing transactions
        # into the same five-minute window.
        for offset, cluster_index in enumerate(
            cluster_indices,
            start=1
        ):

            df.loc[
                cluster_index,
                "timestamp"
            ] = (
                base_time
                + pd.Timedelta(
                    minutes=offset
                )
            )

            # These transactions are also part
            # of the fraudulent burst.
            df.loc[
                cluster_index,
                "is_fraud"
            ] = 1

            df.loc[
                cluster_index,
                "fraud_pattern"
            ] = "velocity_anomaly"


# ============================================================
# NEW DEVICE
# ============================================================

def inject_new_device(
    df,
    index
):

    df.loc[
        index,
        "device_id"
    ] = (
        f"DEV_{rng.integers(100000, 999999)}"
    )


# ============================================================
# LOCATION ANOMALY
# ============================================================

def inject_location_anomaly(
    df,
    index,
    customer
):

    current_location = customer[
        "location"
    ]

    other_locations = [
        location
        for location in LOCATIONS
        if location != current_location
    ]

    df.loc[
        index,
        "location"
    ] = rng.choice(
        other_locations
    )


# ============================================================
# TIME ANOMALY
# ============================================================

def inject_time_anomaly(
    df,
    index
):

    timestamp = df.loc[
        index,
        "timestamp"
    ]

    df.loc[
        index,
        "timestamp"
    ] = timestamp.replace(
        hour=int(
            rng.choice(
                [0, 1, 2, 3, 4]
            )
        )
    )


# ============================================================
# COMBINED ANOMALY
# ============================================================

def inject_combined_anomaly(
    df,
    index,
    customer
):

    # --------------------------------------------------------
    # Large amount
    # --------------------------------------------------------

    df.loc[
        index,
        "amount"
    ] = round(
        customer["avg_amount"]
        * rng.uniform(
            5,
            12
        ),
        2
    )

    # --------------------------------------------------------
    # New device
    # --------------------------------------------------------

    df.loc[
        index,
        "device_id"
    ] = (
        f"DEV_{rng.integers(100000, 999999)}"
    )

    # --------------------------------------------------------
    # New location
    # --------------------------------------------------------

    current_location = customer[
        "location"
    ]

    other_locations = [
        location
        for location in LOCATIONS
        if location != current_location
    ]

    df.loc[
        index,
        "location"
    ] = rng.choice(
        other_locations
    )

    # --------------------------------------------------------
    # Unusual time
    # --------------------------------------------------------

    timestamp = df.loc[
        index,
        "timestamp"
    ]

    df.loc[
        index,
        "timestamp"
    ] = timestamp.replace(
        hour=int(
            rng.choice(
                [0, 1, 2, 3, 4]
            )
        )
    )


# ============================================================
# APPLY FRAUD PATTERNS
# ============================================================

def inject_fraud(
    df,
    customers_df
):

    fraud_indices, fraud_patterns = (
        select_fraud_transactions(df)
    )

    print(
        f"Injecting {len(fraud_indices)} "
        f"fraud transactions..."
    )

    for index, pattern in zip(
        fraud_indices,
        fraud_patterns
    ):

        customer_id = df.loc[
            index,
            "customer_id"
        ]

        customer = get_customer(
            customers_df,
            customer_id
        )

        # ----------------------------------------------------
        # Apply scenario
        # ----------------------------------------------------

        if pattern == "amount_anomaly":

            inject_amount_anomaly(
                df,
                index,
                customer
            )

        elif pattern == "velocity_anomaly":

            inject_velocity_anomaly(
                df,
                index,
                customer
            )

        elif pattern == "new_device":

            inject_new_device(
                df,
                index
            )

        elif pattern == "location_anomaly":

            inject_location_anomaly(
                df,
                index,
                customer
            )

        elif pattern == "time_anomaly":

            inject_time_anomaly(
                df,
                index
            )

        elif pattern == "combined_anomaly":

            inject_combined_anomaly(
                df,
                index,
                customer
            )

        # ----------------------------------------------------
        # Mark selected transaction as fraud
        # ----------------------------------------------------

        df.loc[
            index,
            "is_fraud"
        ] = 1

        df.loc[
            index,
            "fraud_pattern"
        ] = pattern

    return df


# ============================================================
# CONTROL FINAL FRAUD COUNT
# ============================================================

def control_fraud_count(
    df,
    customers_df
):

    target_count = int(
        NUM_TRANSACTIONS
        * TARGET_FRAUD_RATE
    )

    current_fraud_indices = df.index[
        df["is_fraud"] == 1
    ]

    current_fraud_count = len(
        current_fraud_indices
    )

    # --------------------------------------------------------
    # If velocity clusters created extra fraud rows,
    # keep only target_count fraud transactions.
    # --------------------------------------------------------

    if current_fraud_count > target_count:

        extra_count = (
            current_fraud_count
            - target_count
        )

        # Prefer removing velocity-generated
        # secondary cluster transactions first.

        removable = df.index[
            (
                df["is_fraud"] == 1
            )
            &
            (
                df["fraud_pattern"]
                == "velocity_anomaly"
            )
        ]

        removable = np.array(
            removable
        )

        if len(removable) >= extra_count:

            remove_indices = rng.choice(
                removable,
                size=extra_count,
                replace=False
            )

        else:

            remove_indices = rng.choice(
                np.array(
                    current_fraud_indices
                ),
                size=extra_count,
                replace=False
            )

        df.loc[
            remove_indices,
            "is_fraud"
        ] = 0

        df.loc[
            remove_indices,
            "fraud_pattern"
        ] = "none"


    # --------------------------------------------------------
    # If somehow fewer fraud transactions exist,
    # promote additional transactions.
    # --------------------------------------------------------

    elif current_fraud_count < target_count:

        additional_count = (
            target_count
            - current_fraud_count
        )

        normal_indices = df.index[
            df["is_fraud"] == 0
        ]

        additional_indices = rng.choice(
            normal_indices,
            size=additional_count,
            replace=False
        )

        for index in additional_indices:

            customer_id = df.loc[
                index,
                "customer_id"
            ]

            customer = get_customer(
                customers_df,
                customer_id
            )

            pattern = rng.choice([
                "amount_anomaly",
                "new_device",
                "location_anomaly",
                "time_anomaly",
                "combined_anomaly",
            ])

            if pattern == "amount_anomaly":

                inject_amount_anomaly(
                    df,
                    index,
                    customer
                )

            elif pattern == "new_device":

                inject_new_device(
                    df,
                    index
                )

            elif pattern == "location_anomaly":

                inject_location_anomaly(
                    df,
                    index,
                    customer
                )

            elif pattern == "time_anomaly":

                inject_time_anomaly(
                    df,
                    index
                )

            elif pattern == "combined_anomaly":

                inject_combined_anomaly(
                    df,
                    index,
                    customer
                )

            df.loc[
                index,
                "is_fraud"
            ] = 1

            df.loc[
                index,
                "fraud_pattern"
            ] = pattern

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("RAZORGUARD DATASET GENERATOR V2")
    print("=" * 60)

    # --------------------------------------------------------
    # Create master data
    # --------------------------------------------------------

    print(
        "\nCreating customer profiles..."
    )

    customers_df = create_customers()

    print(
        "Creating merchant profiles..."
    )

    merchants_df = create_merchants()

    # --------------------------------------------------------
    # Generate normal transactions
    # --------------------------------------------------------

    print(
        "Generating transactions..."
    )

    df = generate_normal_transactions(
        customers_df,
        merchants_df
    )

    # --------------------------------------------------------
    # Inject fraud
    # --------------------------------------------------------

    df = inject_fraud(
        df,
        customers_df
    )

    # --------------------------------------------------------
    # Ensure exact fraud count
    # --------------------------------------------------------

    df = control_fraud_count(
        df,
        customers_df
    )

    # --------------------------------------------------------
    # Reset transaction IDs
    # --------------------------------------------------------

    df = df.reset_index(
        drop=True
    )

    df["transaction_id"] = [
        f"TXN_{i:07d}"
        for i in range(
            len(df)
        )
    ]

    # --------------------------------------------------------
    # Sort chronologically
    # --------------------------------------------------------

    df = (
        df
        .sort_values(
            "timestamp"
        )
        .reset_index(
            drop=True
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    fraud_count = int(
        df["is_fraud"].sum()
    )

    fraud_rate = (
        df["is_fraud"].mean()
        * 100
    )

    print("\n" + "=" * 60)
    print("DATASET GENERATION COMPLETE")
    print("=" * 60)

    print(
        f"\nTotal transactions : "
        f"{len(df):,}"
    )

    print(
        f"Fraud transactions : "
        f"{fraud_count:,}"
    )

    print(
        f"Fraud rate          : "
        f"{fraud_rate:.2f}%"
    )

    print(
        f"Unique customers    : "
        f"{df['customer_id'].nunique():,}"
    )

    print(
        f"Unique merchants    : "
        f"{df['merchant_id'].nunique():,}"
    )

    print("\nFraud patterns:")

    print(
        df[
            df["is_fraud"] == 1
        ]["fraud_pattern"]
        .value_counts()
    )

    print(
        "\nDataset shape:"
    )

    print(
        df.shape
    )

    print(
        "\nDate range:"
    )

    print(
        f"{df['timestamp'].min()} "
        f"→ "
        f"{df['timestamp'].max()}"
    )

    print(
        "\nSaved to:"
    )

    print(
        OUTPUT_FILE
    )

    print("=" * 60)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()