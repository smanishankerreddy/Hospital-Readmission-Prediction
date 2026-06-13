"""
RUN ALL — COMPLETE PIPELINE
Executes every step of the project in order.

Usage:
    python run_all.py

Make sure data/raw/diabetic_data.csv exists before running.
"""

import sys
import os
import time

# Add src to path so all modules are importable
SRC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, SRC_PATH)
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # ensure relative paths work


def header(title: str):
    print("\n" + "═" * 55)
    print(f"  {title}")
    print("═" * 55)


def check_data():
    path = os.path.join("data", "raw", "diabetic_data.csv")
    if not os.path.exists(path):
        print("\n❌  ERROR: Dataset not found!")
        print(f"   Expected: {path}")
        print("\n📥  How to download:")
        print("   1. Visit: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008")
        print("   2. Click Download")
        print("   3. Extract and place diabetic_data.csv in data/raw/")
        sys.exit(1)
    print(f"\n✅  Dataset found: {path}")


def run_step(title: str, func, *args, **kwargs):
    header(title)
    t0 = time.time()
    try:
        result = func(*args, **kwargs)
        elapsed = time.time() - t0
        print(f"\n✅  Done in {elapsed:.1f}s")
        return result
    except Exception as e:
        print(f"\n❌  Failed: {e}")
        raise


if __name__ == "__main__":
    print("\n🏥  HOSPITAL READMISSION PREDICTION")
    print("    Complete Data Science Pipeline")

    # Verify dataset exists
    check_data()

    # Import all modules
    from data_cleaning       import clean_pipeline
    from eda                 import run_eda
    from feature_engineering import feature_pipeline
    from model_training      import train_pipeline
    from explainability      import run_explainability

    # Run each step
    run_step("STEP 1 — DATA CLEANING",        clean_pipeline)
    run_step("STEP 2 — EXPLORATORY DATA ANALYSIS", run_eda)
    run_step("STEP 3 — FEATURE ENGINEERING",  feature_pipeline)
    run_step("STEP 4 — MODEL TRAINING",       train_pipeline)
    run_step("STEP 5 — EXPLAINABILITY (SHAP)", run_explainability)

    print("\n" + "═" * 55)
    print("  🎉  PIPELINE COMPLETE!")
    print("═" * 55)
    print("\n  All outputs saved:")
    print("  • Cleaned data  → data/processed/")
    print("  • Plots         → reports/figures/")
    print("  • Trained model → models/best_model.pkl")
    print("\n  Launch the dashboard:")
    print("  $ streamlit run app/streamlit_app.py\n")
