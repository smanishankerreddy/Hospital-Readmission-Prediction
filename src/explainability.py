"""
STEP 5 — MODEL EXPLAINABILITY (SHAP)
Uses SHAP to explain model predictions globally and locally.
Run after model_training.py
"""

import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split

DATA_PATH   = "data/processed/featured_data.csv"
MODEL_DIR   = "models"
FIGURES_DIR = "reports/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_artifacts():
    model         = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
    scaler        = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    return model, feature_names, scaler


def prepare_data(feature_names: list, scaler):
    df = pd.read_csv(DATA_PATH)
    X  = df[feature_names]
    y  = df["readmitted"]

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2,
                                             random_state=42, stratify=y)
    X_test_sc = scaler.transform(X_test)
    return X_test, X_test_sc, y_test


def compute_shap_values(model, X_test_sc, feature_names: list, sample_size: int = 500):
    """Compute SHAP values on a sample for speed."""
    print(f"Computing SHAP values on {sample_size} samples...")
    idx = np.random.choice(len(X_test_sc), size=min(sample_size, len(X_test_sc)),
                           replace=False)
    X_sample = X_test_sc[idx]

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For binary classifiers, shap_values may be [neg_class, pos_class]
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values

    return shap_vals, X_sample, explainer


# ── Plot 1: SHAP Summary (Beeswarm) ───────────────────────────────────────
def plot_shap_summary(shap_vals, X_sample, feature_names: list):
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_vals,
        X_sample,
        feature_names=feature_names,
        show=False,
        plot_size=None,
        max_display=20
    )
    plt.title("SHAP Summary — Feature Impact on Readmission Risk",
              fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "12_shap_summary.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: reports/figures/12_shap_summary.png")


# ── Plot 2: SHAP Bar (Mean Absolute) ──────────────────────────────────────
def plot_shap_bar(shap_vals, feature_names: list, top_n: int = 15):
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_idx  = np.argsort(mean_abs)[-top_n:]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        [feature_names[i] for i in top_idx],
        mean_abs[top_idx],
        color="#5B8DB8", alpha=0.85, edgecolor="white"
    )
    ax.set_title(f"Top {top_n} Features by Mean |SHAP| Value",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value|")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "13_shap_bar.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: reports/figures/13_shap_bar.png")


# ── Plot 3: SHAP Waterfall for a Single Patient ────────────────────────────
def plot_shap_waterfall(explainer, X_sample, feature_names: list, patient_idx: int = 0):
    """Show why a single patient was predicted high-risk."""
    shap_obj = explainer(X_sample)
    if hasattr(shap_obj, "values") and len(shap_obj.values.shape) == 3:
        # multi-class: take class 1
        shap_obj.values         = shap_obj.values[:, :, 1]
        shap_obj.base_values    = shap_obj.base_values[:, 1]

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.waterfall_plot(shap_obj[patient_idx], max_display=15, show=False)
    plt.title("SHAP Waterfall — Individual Patient Risk Explanation",
              fontsize=13, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "14_shap_waterfall.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: reports/figures/14_shap_waterfall.png")


# ── Plot 4: SHAP Dependence for Top Feature ────────────────────────────────
def plot_shap_dependence(shap_vals, X_sample, feature_names: list):
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_feature_idx  = np.argmax(mean_abs)
    top_feature_name = feature_names[top_feature_idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    shap.dependence_plot(
        top_feature_idx, shap_vals, X_sample,
        feature_names=feature_names,
        ax=ax, show=False
    )
    ax.set_title(f"SHAP Dependence — '{top_feature_name}'",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "15_shap_dependence.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: reports/figures/15_shap_dependence.png")


# ── Main ───────────────────────────────────────────────────────────────────
def run_explainability():
    print("=" * 50)
    print("       SHAP EXPLAINABILITY")
    print("=" * 50)

    model, feature_names, scaler = load_artifacts()
    X_test, X_test_sc, y_test    = prepare_data(feature_names, scaler)

    shap_vals, X_sample, explainer = compute_shap_values(
        model, X_test_sc, feature_names, sample_size=500
    )

    print("\nGenerating SHAP plots...")
    plot_shap_summary(shap_vals, X_sample, feature_names)
    plot_shap_bar(shap_vals, feature_names)
    plot_shap_waterfall(explainer, X_sample, feature_names, patient_idx=0)
    plot_shap_dependence(shap_vals, X_sample, feature_names)

    print("\n✅ Explainability complete — all SHAP plots saved")


if __name__ == "__main__":
    run_explainability()
