"""
STEP 1 — DATA CLEANING
Cleans the raw diabetic_data.csv and saves processed output.
Run this first before any other script.
"""

import pandas as pd
import numpy as np
import os

RAW_PATH = "data/raw/diabetic_data.csv"
OUT_PATH = "data/processed/cleaned_data.csv"

os.makedirs("data/processed", exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def replace_question_marks(df: pd.DataFrame) -> pd.DataFrame:
    """Dataset uses '?' instead of NaN — replace all occurrences."""
    df = df.replace("?", np.nan)
    print("Replaced '?' with NaN")
    return df


def drop_high_missing_columns(df: pd.DataFrame, threshold: float = 0.4) -> pd.DataFrame:
    """Drop columns with more than `threshold` fraction of missing values."""
    missing_frac = df.isnull().mean()
    cols_to_drop = missing_frac[missing_frac > threshold].index.tolist()
    df = df.drop(columns=cols_to_drop)
    print(f"Dropped columns (>{int(threshold*100)}% missing): {cols_to_drop}")
    return df


def remove_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows where:
    - Patient died or was transferred to hospice (not useful for readmission)
    - discharge_disposition_id in [11, 13, 14, 19, 20, 21]
    """
    invalid_discharge = [11, 13, 14, 19, 20, 21]
    before = len(df)
    df = df[~df["discharge_disposition_id"].isin(invalid_discharge)]
    print(f"Removed {before - len(df):,} rows with invalid discharge disposition")
    return df


def keep_first_encounter(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the first hospital visit per patient to avoid data leakage."""
    before = len(df)
    df = df.sort_values("encounter_id").drop_duplicates(subset="patient_nbr", keep="first")
    print(f"Removed {before - len(df):,} duplicate patient encounters")
    return df


def clean_race(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing race with 'Unknown'."""
    df["race"] = df["race"].fillna("Unknown")
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode target variable:
    '<30'  → 1  (readmitted within 30 days — positive class)
    '>30'  → 0
    'NO'   → 0
    """
    df["readmitted"] = df["readmitted"].map({"<30": 1, ">30": 0, "NO": 0})
    print(f"Target distribution:\n{df['readmitted'].value_counts(normalize=True).round(3)}")
    return df


def drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop identifier columns that don't carry predictive signal."""
    id_cols = ["encounter_id", "patient_nbr"]
    df = df.drop(columns=id_cols)
    print(f"Dropped ID columns: {id_cols}")
    return df


def map_age_to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert age brackets to ordinal midpoints."""
    age_map = {
        "[0-10)": 5, "[10-20)": 15, "[20-30)": 25,
        "[30-40)": 35, "[40-50)": 45, "[50-60)": 55,
        "[60-70)": 65, "[70-80)": 75, "[80-90)": 85,
        "[90-100)": 95
    }
    df["age"] = df["age"].map(age_map)
    return df


def clean_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with Unknown/Invalid gender (very few)."""
    before = len(df)
    df = df[df["gender"].isin(["Male", "Female"])]
    df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
    print(f"Removed {before - len(df)} rows with invalid gender")
    return df


def clean_pipeline(path: str = RAW_PATH) -> pd.DataFrame:
    df = load_data(path)
    df = replace_question_marks(df)
    df = drop_high_missing_columns(df)
    df = remove_invalid_rows(df)
    df = keep_first_encounter(df)
    df = clean_race(df)
    df = encode_target(df)
    df = drop_id_columns(df)
    df = map_age_to_numeric(df)
    df = clean_gender(df)

    # Final summary
    print(f"\n✅ Cleaned dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"   Missing values remaining: {df.isnull().sum().sum():,}")

    df.to_csv(OUT_PATH, index=False)
    print(f"   Saved to: {OUT_PATH}")
    return df


if __name__ == "__main__":
    df = clean_pipeline()
