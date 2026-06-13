"""
STEP 3 — EXPLORATORY DATA ANALYSIS (EDA)
Generates and saves all key visualizations.
Run after data_cleaning.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

DATA_PATH   = "data/processed/cleaned_data.csv"
FIGURES_DIR = "reports/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
COLORS = {"positive": "#E05C5C", "negative": "#5B8DB8", "neutral": "#6AAB8E"}


def save(fig, name: str):
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Plot 1: Target Class Distribution ─────────────────────────────────────
def plot_target_distribution(df: pd.DataFrame):
    counts = df["readmitted"].value_counts()
    labels = ["Not Readmitted (<30d)", "Readmitted (<30d)"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts.values,
                  color=[COLORS["negative"], COLORS["positive"]],
                  edgecolor="white", linewidth=1.5, width=0.5)

    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=11)

    ax.set_title("Target Variable Distribution", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Number of Patients")
    ax.set_ylim(0, counts.max() * 1.15)
    sns.despine()
    save(fig, "01_target_distribution.png")


# ── Plot 2: Readmission Rate by Age Group ─────────────────────────────────
def plot_readmission_by_age(df: pd.DataFrame):
    age_rates = df.groupby("age")["readmitted"].mean().reset_index()
    age_rates["age_label"] = age_rates["age"].astype(str)
    age_rates = age_rates.sort_values("age")

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(age_rates["age_label"], age_rates["readmitted"] * 100,
                  color=COLORS["positive"], alpha=0.85, edgecolor="white")

    for bar, val in zip(bars, age_rates["readmitted"] * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_title("30-Day Readmission Rate by Age Group", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Age (midpoint)")
    ax.set_ylabel("Readmission Rate (%)")
    sns.despine()
    save(fig, "02_readmission_by_age.png")


# ── Plot 3: Numeric Feature Distributions ─────────────────────────────────
def plot_numeric_distributions(df: pd.DataFrame):
    num_cols = ["time_in_hospital", "num_lab_procedures",
                "num_procedures", "num_medications",
                "number_diagnoses", "number_inpatient"]
    num_cols = [c for c in num_cols if c in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for ax, col in zip(axes, num_cols):
        for val, color, label in [(0, COLORS["negative"], "Not Readmitted"),
                                  (1, COLORS["positive"], "Readmitted (<30d)")]:
            subset = df[df["readmitted"] == val][col]
            ax.hist(subset, bins=20, alpha=0.6, color=color, label=label, density=True)
        ax.set_title(col.replace("_", " ").title(), fontsize=11)
        ax.set_ylabel("Density")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=10)
    fig.suptitle("Numeric Feature Distributions by Readmission", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save(fig, "03_numeric_distributions.png")


# ── Plot 4: Correlation Heatmap ────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame):
    num_df = df.select_dtypes(include=[np.number])
    # Only take top 15 most correlated with target
    corr_with_target = num_df.corr()["readmitted"].abs().drop("readmitted").nlargest(14)
    top_cols = list(corr_with_target.index) + ["readmitted"]

    corr = num_df[top_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation Heatmap (Top 14 Features + Target)",
                 fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    save(fig, "04_correlation_heatmap.png")


# ── Plot 5: Readmission Rate by Number of Inpatient Visits ────────────────
def plot_readmission_by_inpatient(df: pd.DataFrame):
    if "number_inpatient" not in df.columns:
        return
    df2 = df.copy()
    df2["inpatient_bucket"] = pd.cut(df["number_inpatient"],
                                     bins=[-1, 0, 1, 2, 3, 100],
                                     labels=["0", "1", "2", "3", "4+"])
    rates = df2.groupby("inpatient_bucket")["readmitted"].mean() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(rates.index.astype(str), rates.values,
                  color=COLORS["positive"], alpha=0.85, edgecolor="white", width=0.5)
    for bar, val in zip(bars, rates.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha="center", fontsize=10)
    ax.set_title("Readmission Rate vs. Prior Inpatient Visits", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Inpatient Visits")
    ax.set_ylabel("Readmission Rate (%)")
    sns.despine()
    save(fig, "05_readmission_by_inpatient.png")


# ── Plot 6: Readmission Rate by Race ──────────────────────────────────────
def plot_readmission_by_race(df: pd.DataFrame):
    if "race" not in df.columns:
        return
    rates = df.groupby("race")["readmitted"].mean().sort_values(ascending=False) * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(rates.index, rates.values,
                   color=COLORS["neutral"], alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, rates.values):
        ax.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=10)
    ax.set_title("Readmission Rate by Race", fontsize=14, fontweight="bold")
    ax.set_xlabel("Readmission Rate (%)")
    sns.despine()
    save(fig, "06_readmission_by_race.png")


# ── Plot 7: Time in Hospital vs. Readmission ──────────────────────────────
def plot_time_in_hospital(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5))
    for val, color, label in [(0, COLORS["negative"], "Not Readmitted"),
                              (1, COLORS["positive"], "Readmitted (<30d)")]:
        data = df[df["readmitted"] == val]["time_in_hospital"]
        ax.hist(data, bins=14, alpha=0.65, color=color, label=label, density=True, edgecolor="white")

    ax.set_title("Time in Hospital by Readmission Status", fontsize=14, fontweight="bold")
    ax.set_xlabel("Days in Hospital")
    ax.set_ylabel("Density")
    ax.legend()
    sns.despine()
    save(fig, "07_time_in_hospital.png")


# ── Plot 8: Missing Value Summary ─────────────────────────────────────────
def plot_missing_values(df: pd.DataFrame):
    missing = df.isnull().mean().sort_values(ascending=False)
    missing = missing[missing > 0]
    if len(missing) == 0:
        print("  No missing values — skipping missing value plot")
        return

    fig, ax = plt.subplots(figsize=(10, max(4, len(missing) * 0.4)))
    ax.barh(missing.index, missing.values * 100,
            color=COLORS["positive"], alpha=0.8, edgecolor="white")
    ax.set_title("Missing Values by Column (%)", fontsize=14, fontweight="bold")
    ax.set_xlabel("% Missing")
    plt.tight_layout()
    save(fig, "00_missing_values.png")


# ── Run All ────────────────────────────────────────────────────────────────
def run_eda(path: str = DATA_PATH):
    df = pd.read_csv(path)
    print(f"Loaded data for EDA: {df.shape}")
    print("\nGenerating plots...")

    plot_missing_values(df)
    plot_target_distribution(df)
    plot_readmission_by_age(df)
    plot_numeric_distributions(df)
    plot_correlation_heatmap(df)
    plot_readmission_by_inpatient(df)
    plot_readmission_by_race(df)
    plot_time_in_hospital(df)

    print(f"\n✅ All EDA plots saved to: {FIGURES_DIR}/")


if __name__ == "__main__":
    run_eda()
