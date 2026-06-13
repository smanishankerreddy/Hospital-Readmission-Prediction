"""
STEP 4 — MODEL TRAINING
Trains Logistic Regression, Random Forest, and XGBoost.
Handles class imbalance with SMOTE.
Saves best model to models/
"""

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, classification_report,
    confusion_matrix, RocCurveDisplay, average_precision_score
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH   = "data/processed/featured_data.csv"
MODEL_DIR   = "models"
FIGURES_DIR = "reports/figures"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ── Load & Split ───────────────────────────────────────────────────────────
def load_and_split(path: str):
    df = pd.read_csv(path)
    X = df.drop(columns=["readmitted"])
    y = df["readmitted"]
    print(f"Features: {X.shape[1]}  |  Samples: {len(X):,}")
    print(f"Class balance: {y.mean():.2%} positive")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, X.columns.tolist()


# ── Handle Class Imbalance ─────────────────────────────────────────────────
def apply_smote(X_train, y_train):
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE: {len(X_res):,} samples  |  balance: {y_res.mean():.2%}")
    return X_res, y_res


# ── Scale Features ─────────────────────────────────────────────────────────
def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    return X_train_sc, X_test_sc, scaler


# ── Models ─────────────────────────────────────────────────────────────────
def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced",
            n_jobs=-1, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            scale_pos_weight=9,  # ~ratio of negatives to positives
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="auc", random_state=42,
            use_label_encoder=False, verbosity=0
        )
    }


# ── Evaluate One Model ─────────────────────────────────────────────────────
def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc  = roc_auc_score(y_test, y_proba)
    ap   = average_precision_score(y_test, y_proba)

    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"  ROC-AUC : {auc:.4f}")
    print(f"  Avg Prec: {ap:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Readmit', 'Readmit'])}")

    return {"model": model, "auc": auc, "ap": ap, "y_proba": y_proba, "y_pred": y_pred}


# ── Plot ROC Curves (All Models) ───────────────────────────────────────────
def plot_roc_curves(results: dict, y_test):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#5B8DB8", "#6AAB8E", "#E05C5C"]

    for (name, res), color in zip(results.items(), colors):
        RocCurveDisplay.from_predictions(
            y_test, res["y_proba"],
            name=f"{name} (AUC={res['auc']:.3f})",
            color=color, ax=ax
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    sns.despine()
    fig.savefig(os.path.join(FIGURES_DIR, "08_roc_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: reports/figures/08_roc_curves.png")


# ── Plot Confusion Matrix ──────────────────────────────────────────────────
def plot_confusion_matrix(name: str, y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt=",", cmap="Blues",
                xticklabels=["No Readmit", "Readmit"],
                yticklabels=["No Readmit", "Readmit"],
                ax=ax, linewidths=0.5)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    ax.set_title(f"Confusion Matrix — {name}", fontsize=13, fontweight="bold")
    safe_name = name.replace(" ", "_").lower()
    fig.savefig(os.path.join(FIGURES_DIR, f"09_confusion_{safe_name}.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Plot Model Comparison ──────────────────────────────────────────────────
def plot_model_comparison(results: dict):
    names = list(results.keys())
    aucs  = [results[n]["auc"] for n in names]
    aps   = [results[n]["ap"]  for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, aucs, width, label="ROC-AUC",  color="#5B8DB8", alpha=0.85)
    ax.bar(x + width / 2, aps,  width, label="Avg Prec", color="#E05C5C", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend()
    sns.despine()

    for i, (auc, ap) in enumerate(zip(aucs, aps)):
        ax.text(i - width / 2, auc + 0.01, f"{auc:.3f}", ha="center", fontsize=9)
        ax.text(i + width / 2, ap  + 0.01, f"{ap:.3f}",  ha="center", fontsize=9)

    fig.savefig(os.path.join(FIGURES_DIR, "10_model_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: reports/figures/10_model_comparison.png")


# ── Feature Importance (Random Forest) ────────────────────────────────────
def plot_feature_importance(rf_model, feature_names: list, top_n: int = 20):
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        [feature_names[i] for i in indices][::-1],
        importances[indices][::-1],
        color="#6AAB8E", alpha=0.85, edgecolor="white"
    )
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "11_feature_importance.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: reports/figures/11_feature_importance.png")


# ── Main Pipeline ──────────────────────────────────────────────────────────
def train_pipeline(path: str = DATA_PATH):
    print("=" * 50)
    print("       MODEL TRAINING PIPELINE")
    print("=" * 50)

    # 1. Load data
    X_train, X_test, y_train, y_test, feature_names = load_and_split(path)

    # 2. SMOTE on training data only
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    # 3. Scale
    X_train_sc, X_test_sc, _ = scale_features(X_train_res, X_test)

    # 4. Train all models
    models = get_models()
    results = {}
    best_auc = 0
    best_name = None

    for name, model in models.items():
        res = evaluate_model(name, model, X_train_sc, y_train_res, X_test_sc, y_test)
        results[name] = res
        plot_confusion_matrix(name, y_test, res["y_pred"])
        if res["auc"] > best_auc:
            best_auc  = res["auc"]
            best_name = name

    # 5. Plots
    print("\nGenerating plots...")
    plot_roc_curves(results, y_test)
    plot_model_comparison(results)

    if "Random Forest" in results:
        rf_model = results["Random Forest"]["model"]
        plot_feature_importance(rf_model, feature_names)

    # 6. Save best model
    best_model = results[best_name]["model"]
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump(best_model, model_path)
    print(f"\n✅ Best model: {best_name}  (AUC={best_auc:.4f})")
    print(f"   Saved to: {model_path}")

    # Save feature names for later use
    joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.pkl"))
    return results


if __name__ == "__main__":
    train_pipeline()
