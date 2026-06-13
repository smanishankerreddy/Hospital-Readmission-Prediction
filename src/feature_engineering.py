"""
STEP 2 — FEATURE ENGINEERING
Creates new meaningful features from the cleaned dataset.
Run after data_cleaning.py
"""

import pandas as pd
import numpy as np
import os

IN_PATH  = "data/processed/cleaned_data.csv"
OUT_PATH = "data/processed/featured_data.csv"


# ── ICD-9 Diagnosis Code Groups ────────────────────────────────────────────
# Maps ICD-9 codes to 9 disease categories (simplifies 700+ raw codes)
def map_icd9_to_category(code) -> str:
    if pd.isna(code):
        return "Other"
    code = str(code)
    # Remove leading 'E' or 'V' codes
    if code.startswith("E") or code.startswith("V"):
        return "External/Other"
    try:
        num = float(code)
    except ValueError:
        return "Other"

    if 390 <= num <= 459 or num == 785:
        return "Circulatory"
    elif 460 <= num <= 519 or num == 786:
        return "Respiratory"
    elif 520 <= num <= 579 or num == 787:
        return "Digestive"
    elif num == 250:
        return "Diabetes"
    elif 800 <= num <= 999:
        return "Injury"
    elif 710 <= num <= 739:
        return "Musculoskeletal"
    elif 580 <= num <= 629 or num == 788:
        return "Genitourinary"
    elif 140 <= num <= 239:
        return "Neoplasms"
    else:
        return "Other"


# ── Medication columns ─────────────────────────────────────────────────────
MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone"
]


def encode_medications(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode medication columns:
    'No'      → 0  (not prescribed)
    'Steady'  → 1  (prescribed, no change)
    'Up'/'Down' → 2 (dose was changed)
    """
    med_map = {"No": 0, "Steady": 1, "Up": 2, "Down": 2}
    existing_meds = [c for c in MED_COLS if c in df.columns]
    for col in existing_meds:
        df[col] = df[col].map(med_map).fillna(0).astype(int)
    return df


def create_medication_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate medication info into summary features."""
    existing_meds = [c for c in MED_COLS if c in df.columns]
    df["num_meds_prescribed"] = (df[existing_meds] > 0).sum(axis=1)
    df["num_meds_changed"]    = (df[existing_meds] == 2).sum(axis=1)
    df["insulin_prescribed"]  = (df["insulin"] > 0).astype(int) if "insulin" in df.columns else 0
    print(f"Created medication summary features")
    return df


def create_diagnosis_features(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw ICD-9 codes to disease categories."""
    for col in ["diag_1", "diag_2", "diag_3"]:
        if col in df.columns:
            df[f"{col}_cat"] = df[col].apply(map_icd9_to_category)
            df = df.drop(columns=[col])

    # Flag: is primary diagnosis diabetes?
    df["primary_diag_diabetes"] = (df["diag_1_cat"] == "Diabetes").astype(int)
    print("Mapped ICD-9 codes to disease categories")
    return df


def create_utilization_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features that capture healthcare utilization intensity."""
    df["total_visits"] = (
        df.get("number_outpatient", 0) +
        df.get("number_emergency", 0) +
        df.get("number_inpatient", 0)
    )
    df["procedures_per_day"] = (
        df["num_procedures"] / (df["time_in_hospital"] + 1)
    )
    df["lab_per_day"] = (
        df["num_lab_procedures"] / (df["time_in_hospital"] + 1)
    )
    print("Created utilization features")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode remaining categorical columns."""
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    # Remove target if accidentally included
    if "readmitted" in cat_cols:
        cat_cols.remove("readmitted")

    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    print(f"One-hot encoded {len(cat_cols)} categorical columns")
    return df


def feature_pipeline(path: str = IN_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded cleaned data: {df.shape}")

    df = encode_medications(df)
    df = create_medication_features(df)
    df = create_diagnosis_features(df)
    df = create_utilization_features(df)
    df = encode_categoricals(df)

    # Drop any remaining NaN rows
    before = len(df)
    df = df.dropna()
    print(f"Dropped {before - len(df)} rows with remaining NaNs")

    print(f"\n✅ Final feature set: {df.shape[0]:,} rows × {df.shape[1]} columns")
    df.to_csv(OUT_PATH, index=False)
    print(f"   Saved to: {OUT_PATH}")
    return df


if __name__ == "__main__":
    df = feature_pipeline()
