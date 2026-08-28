import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from xgboost import XGBClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/features.csv"
)

MODEL_DIR = Path(
    "models"
)

MODEL_FILE = (
    MODEL_DIR /
    "razorguard_xgboost_pipeline.pkl"
)

RANDOM_SEED = 42


# ============================================================
# BUSINESS COST CONFIGURATION
# ============================================================

# Cost of incorrectly flagging a legitimate transaction.
FALSE_POSITIVE_COST = 20

# Cost of missing a fraudulent transaction.
FALSE_NEGATIVE_COST = 500


# ============================================================
# LOAD DATA
# ============================================================

print("Loading dataset...")

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["timestamp"]
)


# ============================================================
# BASIC VALIDATION
# ============================================================

required_columns = [
    "timestamp",
    "is_fraud",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: "
        f"{missing_columns}"
    )


# ============================================================
# SORT CHRONOLOGICALLY
# ============================================================

print("Sorting transactions chronologically...")

df = (
    df
    .sort_values("timestamp")
    .reset_index(drop=True)
)


# ============================================================
# TIME-BASED TRAIN / VALIDATION / TEST SPLIT
# ============================================================

n = len(df)

train_end = int(
    n * 0.70
)

validation_end = int(
    n * 0.85
)


train_df = df.iloc[
    :train_end
].copy()

validation_df = df.iloc[
    train_end:validation_end
].copy()

test_df = df.iloc[
    validation_end:
].copy()


print("\n" + "=" * 60)

print("DATASET SPLIT")

print("=" * 60)

print(
    f"\nTotal      : {len(df):,}"
)

print(
    f"Training   : {len(train_df):,}"
)

print(
    f"Validation : {len(validation_df):,}"
)

print(
    f"Test       : {len(test_df):,}"
)


# ============================================================
# TARGET
# ============================================================

TARGET = "is_fraud"


y_train = train_df[TARGET]

y_validation = validation_df[TARGET]

y_test = test_df[TARGET]


# ============================================================
# FRAUD DISTRIBUTION
# ============================================================

print("\nFraud distribution:")

print(
    f"Training fraud   : "
    f"{y_train.mean() * 100:.2f}%"
)

print(
    f"Validation fraud : "
    f"{y_validation.mean() * 100:.2f}%"
)

print(
    f"Test fraud       : "
    f"{y_test.mean() * 100:.2f}%"
)


# ============================================================
# REMOVE NON-MODEL COLUMNS
# ============================================================

# These columns should NOT be used by the ML model:
#
# timestamp:
#     Used only for chronological splitting.
#
# transaction/customer/device/merchant IDs:
#     Identifiers rather than behavioral signals.
#
# is_fraud:
#     Target variable.

columns_to_remove = [
    TARGET,
    "timestamp",
    "transaction_id",
    "merchant_id",
    "customer_id",
    "device_id",
]


# Only remove columns that actually exist.
columns_to_remove = [
    column
    for column in columns_to_remove
    if column in df.columns
]


X_train = train_df.drop(
    columns=columns_to_remove
)

X_validation = validation_df.drop(
    columns=columns_to_remove
)

X_test = test_df.drop(
    columns=columns_to_remove
)


# ============================================================
# COLUMN TYPES
# ============================================================

categorical_features = (
    X_train
    .select_dtypes(
        include=["object", "str"]
    )
    .columns
    .tolist()
)


numerical_features = (
    X_train
    .select_dtypes(
        include=["number"]
    )
    .columns
    .tolist()
)


print("\nCategorical features:")

print(
    categorical_features
)


print("\nNumerical features:")

print(
    numerical_features
)


# ============================================================
# NUMERICAL PREPROCESSING
# ============================================================

numerical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        )
    ]
)


# ============================================================
# CATEGORICAL PREPROCESSING
# ============================================================

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        ),
    ]
)


# ============================================================
# PREPROCESSOR
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),

        (
            "categorical",
            categorical_pipeline,
            categorical_features
        ),
    ]
)


# ============================================================
# HANDLE CLASS IMBALANCE
# ============================================================

negative_count = (
    y_train == 0
).sum()

positive_count = (
    y_train == 1
).sum()


if positive_count == 0:

    raise ValueError(
        "Training dataset contains no fraud transactions."
    )


scale_pos_weight = (
    negative_count /
    positive_count
)


print(
    f"\nXGBoost scale_pos_weight: "
    f"{scale_pos_weight:.2f}"
)


# ============================================================
# XGBOOST MODEL
# ============================================================

xgb_model = XGBClassifier(

    n_estimators=300,

    max_depth=5,

    learning_rate=0.05,

    subsample=0.8,

    colsample_bytree=0.8,

    min_child_weight=3,

    gamma=0.1,

    scale_pos_weight=scale_pos_weight,

    objective="binary:logistic",

    eval_metric="auc",

    random_state=RANDOM_SEED,

    n_jobs=-1,
)


# ============================================================
# COMPLETE ML PIPELINE
# ============================================================

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            xgb_model
        ),
    ]
)


# ============================================================
# TRAIN MODEL
# ============================================================

print(
    "\nTraining XGBoost..."
)

model.fit(
    X_train,
    y_train
)


print(
    "XGBoost training complete."
)


# ============================================================
# VALIDATION PROBABILITIES
# ============================================================

print(
    "\nGenerating validation probabilities..."
)

validation_probability = (
    model
    .predict_proba(
        X_validation
    )[:, 1]
)


# ============================================================
# THRESHOLD / BUSINESS COST OPTIMIZATION
# ============================================================

print(
    "\nSearching for cost-optimal threshold..."
)

threshold_results = []


# Test thresholds from 0.05 to 0.95.
#
# We use the VALIDATION set here.
#
# The TEST set remains untouched.

for threshold in np.arange(
    0.05,
    0.96,
    0.01
):

    validation_prediction = (
        validation_probability
        >= threshold
    ).astype(int)


    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    tn, fp, fn, tp = (
        confusion_matrix(
            y_validation,
            validation_prediction,
            labels=[0, 1]
        ).ravel()
    )


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    precision = precision_score(
        y_validation,
        validation_prediction,
        zero_division=0
    )


    recall = recall_score(
        y_validation,
        validation_prediction,
        zero_division=0
    )


    f1 = f1_score(
        y_validation,
        validation_prediction,
        zero_division=0
    )


    # --------------------------------------------------------
    # BUSINESS COST
    # --------------------------------------------------------

    false_positive_cost = (
        fp *
        FALSE_POSITIVE_COST
    )


    false_negative_cost = (
        fn *
        FALSE_NEGATIVE_COST
    )


    total_cost = (
        false_positive_cost
        +
        false_negative_cost
    )


    threshold_results.append({

        "threshold":
            round(
                float(threshold),
                2
            ),

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "true_positives":
            tp,

        "false_positives":
            fp,

        "true_negatives":
            tn,

        "false_negatives":
            fn,

        "false_positive_cost":
            false_positive_cost,

        "false_negative_cost":
            false_negative_cost,

        "total_cost":
            total_cost,
    })


# ============================================================
# CREATE THRESHOLD RESULTS DATAFRAME
# ============================================================

threshold_df = pd.DataFrame(
    threshold_results
)


# ============================================================
# FIND BEST BUSINESS THRESHOLD
# ============================================================

best_row = threshold_df.loc[
    threshold_df["total_cost"].idxmin()
]


best_threshold = float(
    best_row["threshold"]
)


print("\n" + "=" * 60)

print(
    "COST OPTIMIZATION RESULTS"
)

print("=" * 60)

print(
    f"\nBest threshold        : "
    f"{best_threshold:.2f}"
)

print(
    f"Validation precision  : "
    f"{best_row['precision']:.4f}"
)

print(
    f"Validation recall     : "
    f"{best_row['recall']:.4f}"
)

print(
    f"Validation F1         : "
    f"{best_row['f1']:.4f}"
)

print(
    f"Validation FP         : "
    f"{int(best_row['false_positives'])}"
)

print(
    f"Validation FN         : "
    f"{int(best_row['false_negatives'])}"
)

print(
    f"Validation FP cost    : "
    f"₹{best_row['false_positive_cost']:,.0f}"
)

print(
    f"Validation FN cost    : "
    f"₹{best_row['false_negative_cost']:,.0f}"
)

print(
    f"Validation total cost : "
    f"₹{best_row['total_cost']:,.0f}"
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print(
    "\nEvaluating on held-out test set..."
)


test_probability = (
    model
    .predict_proba(
        X_test
    )[:, 1]
)


# Apply the threshold selected ONLY
# using the validation set.

test_prediction = (
    test_probability
    >= best_threshold
).astype(int)


# ============================================================
# TEST METRICS
# ============================================================

precision = precision_score(
    y_test,
    test_prediction,
    zero_division=0
)


recall = recall_score(
    y_test,
    test_prediction,
    zero_division=0
)


f1 = f1_score(
    y_test,
    test_prediction,
    zero_division=0
)


roc_auc = roc_auc_score(
    y_test,
    test_probability
)


# ============================================================
# TEST CONFUSION MATRIX
# ============================================================

tn, fp, fn, tp = (
    confusion_matrix(
        y_test,
        test_prediction,
        labels=[0, 1]
    ).ravel()
)


# ============================================================
# TEST BUSINESS COST
# ============================================================

test_fp_cost = (
    fp *
    FALSE_POSITIVE_COST
)


test_fn_cost = (
    fn *
    FALSE_NEGATIVE_COST
)


test_total_cost = (
    test_fp_cost
    +
    test_fn_cost
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)

print(
    "RAZORGUARD XGBOOST RESULTS"
)

print("=" * 60)

print(
    f"\nThreshold : "
    f"{best_threshold:.2f}"
)

print(
    f"Precision : "
    f"{precision:.4f}"
)

print(
    f"Recall    : "
    f"{recall:.4f}"
)

print(
    f"F1 Score  : "
    f"{f1:.4f}"
)

print(
    f"ROC-AUC   : "
    f"{roc_auc:.4f}"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print(
    "\nConfusion Matrix:"
)

print(
    np.array([
        [tn, fp],
        [fn, tp]
    ])
)


# ============================================================
# CONFUSION MATRIX DETAILS
# ============================================================

print(
    "\nTrue Positives  : "
    f"{tp}"
)

print(
    "False Positives : "
    f"{fp}"
)

print(
    "True Negatives  : "
    f"{tn}"
)

print(
    "False Negatives : "
    f"{fn}"
)


# ============================================================
# BUSINESS COST
# ============================================================

print(
    "\nBusiness cost:"
)

print(
    f"False-positive cost : "
    f"₹{test_fp_cost:,.0f}"
)

print(
    f"False-negative cost : "
    f"₹{test_fn_cost:,.0f}"
)

print(
    f"Total estimated cost: "
    f"₹{test_total_cost:,.0f}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print(
    "\nClassification Report:"
)

print(
    classification_report(
        y_test,
        test_prediction,
        zero_division=0
    )
)


# ============================================================
# SAVE MODEL
# ============================================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


joblib.dump(
    model,
    MODEL_FILE
)


print(
    "\nModel saved to:"
)

print(
    MODEL_FILE
)


# ============================================================
# SAVE THRESHOLD CONFIGURATION
# ============================================================

threshold_config = {

    "threshold":
        best_threshold,

    "false_positive_cost":
        FALSE_POSITIVE_COST,

    "false_negative_cost":
        FALSE_NEGATIVE_COST,

    "precision":
        float(precision),

    "recall":
        float(recall),

    "f1":
        float(f1),

    "roc_auc":
        float(roc_auc),
}


THRESHOLD_FILE = (
    MODEL_DIR /
    "risk_config.json"
)


import json

with open(
    THRESHOLD_FILE,
    "w"
) as f:

    json.dump(
        threshold_config,
        f,
        indent=4
    )


print(
    "\nRisk configuration saved to:"
)

print(
    THRESHOLD_FILE
)

print(
    "\n" + "=" * 60
)

print(
    "TRAINING COMPLETE"
)

print(
    "=" * 60
)