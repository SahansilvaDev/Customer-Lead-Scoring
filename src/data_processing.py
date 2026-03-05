"""
Data Processing Module for Customer Lead Scoring
=================================================
Handles:
- Loading raw data
- Missing value imputation
- Feature engineering (2+ transformations)
- Categorical encoding
- Feature scaling
- Train/test split
- Saving processed data and preprocessing artifacts
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CATEGORICAL_COLS = ["industry", "country", "inquiry_type", "lead_source", "company_size"]
NUMERICAL_COLS = ["budget", "previous_interaction_count", "lead_age_days",
                  "website_visits", "email_open_rate"]
TARGET = "converted"
TEST_SIZE = 0.2
SEED = 42


# ---------------------------------------------------------------------------
# 1.  Load
# ---------------------------------------------------------------------------
def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns from {path}")
    return df


# ---------------------------------------------------------------------------
# 2.  Handle missing values
# ---------------------------------------------------------------------------
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values:
    - Numerical columns → median (robust to outliers in budget)
    - Categorical columns → mode (most frequent value)
    """
    df = df.copy()

    for col in NUMERICAL_COLS:
        if df[col].isnull().any():
            median_val = df[col].median()
            n_missing = df[col].isnull().sum()
            df[col] = df[col].fillna(median_val)
            print(f"  [{col}] Imputed {n_missing} missing values with median={median_val:.4f}")

    for col in CATEGORICAL_COLS:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            n_missing = df[col].isnull().sum()
            df[col] = df[col].fillna(mode_val)
            print(f"  [{col}] Imputed {n_missing} missing values with mode='{mode_val}'")

    return df


# ---------------------------------------------------------------------------
# 3.  Feature engineering  (≥ 2 transformations required)
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features to improve predictive power:

    1. log_budget        – Log-transform of budget to reduce right-skew.
    2. interaction_rate  – previous_interaction_count / lead_age_days;
                           captures engagement intensity.
    3. engagement_score  – Composite: website_visits * email_open_rate;
                           combines two engagement signals.
    4. budget_per_visit  – budget / (website_visits + 1);
                           proxy for lead quality / seriousness.
    """
    df = df.copy()

    # Transformation 1: Log of budget (handles right-skewed distribution)
    df["log_budget"] = np.log1p(df["budget"])

    # Transformation 2: Interaction rate (engagement intensity)
    df["interaction_rate"] = df["previous_interaction_count"] / (df["lead_age_days"] + 1)

    # Transformation 3: Engagement score (composite metric)
    df["engagement_score"] = df["website_visits"] * df["email_open_rate"]

    # Transformation 4: Budget per visit
    df["budget_per_visit"] = df["budget"] / (df["website_visits"] + 1)

    print("  Engineered 4 new features: log_budget, interaction_rate, engagement_score, budget_per_visit")
    return df


# ---------------------------------------------------------------------------
# 4.  Encode categorical variables
# ---------------------------------------------------------------------------
def encode_categoricals(df: pd.DataFrame, encoders: dict | None = None,
                        fit: bool = True) -> tuple[pd.DataFrame, dict]:
    """
    Label-encode categorical columns.
    If fit=True, fit new encoders; otherwise use provided ones (for inference).
    Returns (encoded_df, encoders_dict).
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            # Handle unseen labels gracefully at inference
            known = set(le.classes_)
            df[col] = df[col].astype(str).apply(
                lambda x, _le=le, _known=known: _le.transform([x])[0] if x in _known else -1
            )

    return df, encoders


# ---------------------------------------------------------------------------
# 5.  Scale numerical features
# ---------------------------------------------------------------------------
def get_feature_columns() -> list[str]:
    """Return the final list of feature columns (after engineering)."""
    engineered = ["log_budget", "interaction_rate", "engagement_score", "budget_per_visit"]
    return NUMERICAL_COLS + CATEGORICAL_COLS + engineered


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame,
                   scaler: StandardScaler | None = None,
                   fit: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    StandardScaler on numerical + engineered features.
    Categorical (label-encoded) columns are left as-is.
    """
    num_cols = NUMERICAL_COLS + ["log_budget", "interaction_rate", "engagement_score", "budget_per_visit"]

    if fit:
        scaler = StandardScaler()
        X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    else:
        X_train[num_cols] = scaler.transform(X_train[num_cols])

    X_test[num_cols] = scaler.transform(X_test[num_cols])
    return X_train, X_test, scaler


# ---------------------------------------------------------------------------
# 6.  Full preprocessing pipeline
# ---------------------------------------------------------------------------
def preprocess(raw_path: str, processed_dir: str, artifacts_dir: str) -> dict:
    """
    End-to-end preprocessing:
    Load → Impute → Engineer → Encode → Split → Scale → Save.

    Returns dict with paths to saved artifacts.
    """
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Loading raw data")
    print("=" * 60)
    df = load_raw_data(raw_path)

    print("\n" + "=" * 60)
    print("STEP 2: Handling missing values")
    print("=" * 60)
    df = handle_missing_values(df)

    print("\n" + "=" * 60)
    print("STEP 3: Feature engineering")
    print("=" * 60)
    df = engineer_features(df)

    print("\n" + "=" * 60)
    print("STEP 4: Encoding categorical variables")
    print("=" * 60)
    df, encoders = encode_categoricals(df, fit=True)

    print("\n" + "=" * 60)
    print("STEP 5: Train / Test split")
    print("=" * 60)
    feature_cols = get_feature_columns()
    X = df[feature_cols]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    print(f"  Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    print(f"  Train conversion rate: {y_train.mean():.2%}")
    print(f"  Test  conversion rate: {y_test.mean():.2%}")

    print("\n" + "=" * 60)
    print("STEP 6: Scaling features")
    print("=" * 60)
    X_train, X_test, scaler = scale_features(
        X_train.copy(), X_test.copy(), fit=True
    )
    print("  Applied StandardScaler to numerical + engineered features")

    # ---- Save artifacts ----
    train_path = os.path.join(processed_dir, "train.csv")
    test_path = os.path.join(processed_dir, "test.csv")

    pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1).to_csv(train_path, index=False)
    pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1).to_csv(test_path, index=False)

    scaler_path = os.path.join(artifacts_dir, "scaler.joblib")
    encoders_path = os.path.join(artifacts_dir, "encoders.joblib")
    features_path = os.path.join(artifacts_dir, "feature_columns.json")

    joblib.dump(scaler, scaler_path)
    joblib.dump(encoders, encoders_path)
    with open(features_path, "w") as f:
        json.dump(feature_cols, f)

    print(f"\n  Saved processed data to {processed_dir}")
    print(f"  Saved scaler & encoders to {artifacts_dir}")

    return {
        "train_path": train_path,
        "test_path": test_path,
        "scaler_path": scaler_path,
        "encoders_path": encoders_path,
        "features_path": features_path,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_path = os.path.join(project_root, "data", "raw", "leads.csv")
    processed_dir = os.path.join(project_root, "data", "processed")
    artifacts_dir = os.path.join(project_root, "models")

    preprocess(raw_path, processed_dir, artifacts_dir)
