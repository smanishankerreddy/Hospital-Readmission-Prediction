"""
STEP 6 — STREAMLIT DASHBOARD
Interactive web app for hospital readmission prediction.
Run with: streamlit run app/streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# ── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hospital Readmission Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 700;
        color: #1a1a2e; margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem; color: #555; margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa; border-radius: 10px;
        padding: 1.2rem; text-align: center;
        border-left: 4px solid #E05C5C;
    }
    .metric-card-green {
        background: #f8f9fa; border-radius: 10px;
        padding: 1.2rem; text-align: center;
        border-left: 4px solid #6AAB8E;
    }
    .risk-high {
        background: #fdecea; border-radius: 8px;
        padding: 1rem; color: #c0392b; font-weight: 600;
        font-size: 1.1rem; text-align: center;
    }
    .risk-low {
        background: #eafaf1; border-radius: 8px;
        padding: 1rem; color: #1e8449; font-weight: 600;
        font-size: 1.1rem; text-align: center;
    }
    .section-title {
        font-size: 1.2rem; font-weight: 600;
        color: #1a1a2e; border-bottom: 2px solid #E05C5C;
        padding-bottom: 0.3rem; margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Load Model Artifacts ───────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model_dir = "models"
    try:
        model         = joblib.load(os.path.join(model_dir, "best_model.pkl"))
        feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))
        scaler        = joblib.load(os.path.join(model_dir, "scaler.pkl"))
        return model, feature_names, scaler
    except FileNotFoundError:
        return None, None, None


@st.cache_data
def load_data():
    try:
        return pd.read_csv("data/processed/featured_data.csv")
    except FileNotFoundError:
        return None


# ── Sidebar Navigation ─────────────────────────────────────────────────────
st.sidebar.markdown("## 🏥 Navigation")
page = st.sidebar.radio(
    "",
    ["🏠 Overview", "🔮 Predict Patient Risk", "📊 Data Analytics", "📈 Model Performance"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**About this project**")
st.sidebar.info(
    "Predicts 30-day readmission risk for diabetic patients.\n\n"
    "Dataset: UCI Diabetes 130-US Hospitals\n"
    "~70,000 cleaned patient records"
)


# ══════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown('<p class="main-header">🏥 Hospital Readmission Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">A complete end-to-end Data Science project · UCI Diabetes Dataset</p>', unsafe_allow_html=True)

    df = load_data()

    if df is not None:
        col1, col2, col3, col4 = st.columns(4)
        total        = len(df)
        readmitted   = df["readmitted"].sum()
        not_readmit  = total - readmitted
        readmit_rate = readmitted / total * 100

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:2rem;font-weight:700;color:#1a1a2e">{total:,}</div>
                <div style="color:#666;font-size:0.9rem">Total Patients</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:2rem;font-weight:700;color:#E05C5C">{readmitted:,}</div>
                <div style="color:#666;font-size:0.9rem">Readmitted (&lt;30 days)</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card-green">
                <div style="font-size:2rem;font-weight:700;color:#6AAB8E">{not_readmit:,}</div>
                <div style="color:#666;font-size:0.9rem">Not Readmitted</div>
            </div>""", unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:2rem;font-weight:700;color:#5B8DB8">{readmit_rate:.1f}%</div>
                <div style="color:#666;font-size:0.9rem">Readmission Rate</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

    # Pipeline Steps
    st.markdown('<p class="section-title">📋 Project Pipeline</p>', unsafe_allow_html=True)
    steps = [
        ("1️⃣", "Data Collection",     "UCI repository — 101,766 records, 50 features"),
        ("2️⃣", "Data Cleaning",       "Handle missing values, duplicates, invalid rows"),
        ("3️⃣", "Feature Engineering", "ICD-9 grouping, medication features, utilization metrics"),
        ("4️⃣", "EDA",                 "Distributions, correlations, readmission patterns"),
        ("5️⃣", "Modeling",            "Logistic Regression, Random Forest, XGBoost + SMOTE"),
        ("6️⃣", "Explainability",      "SHAP values — global & individual patient explanations"),
        ("7️⃣", "Dashboard",           "This Streamlit app — interactive predictions & analytics"),
    ]
    for icon, title, desc in steps:
        st.markdown(f"**{icon} {title}** — {desc}")

    # Show saved plots if they exist
    fig_dir = "reports/figures"
    if os.path.exists(fig_dir):
        img_files = sorted([f for f in os.listdir(fig_dir) if f.endswith(".png")])
        if img_files:
            st.markdown("---")
            st.markdown('<p class="section-title">🖼️ Generated Visualizations</p>', unsafe_allow_html=True)
            cols = st.columns(2)
            for i, fname in enumerate(img_files[:6]):
                with cols[i % 2]:
                    st.image(os.path.join(fig_dir, fname),
                             caption=fname.replace("_", " ").replace(".png", ""),
                             use_column_width=True)


# ══════════════════════════════════════════════════════════════════════════
# PAGE 2: PREDICT PATIENT RISK
# ══════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict Patient Risk":
    st.markdown('<p class="main-header">🔮 Patient Risk Prediction</p>', unsafe_allow_html=True)
    st.markdown("Enter patient details to predict 30-day readmission risk.")

    model, feature_names, scaler = load_artifacts()

    if model is None:
        st.error("⚠️ Model not found. Please run `src/model_training.py` first.")
        st.stop()

    st.markdown('<p class="section-title">Patient Information</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        age              = st.slider("Age", 5, 95, 65, step=10)
        time_in_hospital = st.slider("Days in Hospital", 1, 14, 4)
        num_lab          = st.slider("# Lab Procedures", 1, 100, 45)
        num_procedures   = st.slider("# Procedures", 0, 6, 1)

    with col2:
        num_medications  = st.slider("# Medications", 1, 30, 15)
        num_diagnoses    = st.slider("# Diagnoses", 1, 16, 7)
        num_inpatient    = st.slider("Prior Inpatient Visits", 0, 10, 1)
        num_emergency    = st.slider("Prior Emergency Visits", 0, 10, 0)

    with col3:
        num_outpatient   = st.slider("Prior Outpatient Visits", 0, 20, 0)
        insulin          = st.selectbox("Insulin", ["No", "Steady", "Up", "Down"])
        a1c_result       = st.selectbox("HbA1c Result", ["None", "Norm", ">7", ">8"])
        gender           = st.selectbox("Gender", ["Female", "Male"])

    # ── Build input vector ─────────────────────────────────────────────────
    insulin_map  = {"No": 0, "Steady": 1, "Up": 2, "Down": 2}
    gender_val   = 1 if gender == "Male" else 0
    insulin_val  = insulin_map[insulin]

    # Create a zero-filled row with all expected features
    input_dict = {f: 0 for f in feature_names}

    # Fill known features
    known = {
        "age": age,
        "time_in_hospital": time_in_hospital,
        "num_lab_procedures": num_lab,
        "num_procedures": num_procedures,
        "num_medications": num_medications,
        "number_diagnoses": num_diagnoses,
        "number_inpatient": num_inpatient,
        "number_emergency": num_emergency,
        "number_outpatient": num_outpatient,
        "insulin": insulin_val,
        "gender": gender_val,
        "total_visits": num_inpatient + num_emergency + num_outpatient,
        "procedures_per_day": num_procedures / (time_in_hospital + 1),
        "lab_per_day": num_lab / (time_in_hospital + 1),
        "insulin_prescribed": 1 if insulin != "No" else 0,
    }
    for k, v in known.items():
        if k in input_dict:
            input_dict[k] = v

    input_df = pd.DataFrame([input_dict])
    input_sc = scaler.transform(input_df)

    # ── Predict ────────────────────────────────────────────────────────────
    if st.button("🔮 Predict Readmission Risk", type="primary", use_container_width=True):
        proba     = model.predict_proba(input_sc)[0][1]
        risk_pct  = proba * 100

        st.markdown("---")
        col_res1, col_res2 = st.columns([1, 2])

        with col_res1:
            if proba >= 0.5:
                st.markdown(f"""
                <div class="risk-high">
                    ⚠️ HIGH RISK<br>
                    <span style="font-size:2.5rem">{risk_pct:.1f}%</span><br>
                    <small>Readmission probability</small>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="risk-low">
                    ✅ LOW RISK<br>
                    <span style="font-size:2.5rem">{risk_pct:.1f}%</span><br>
                    <small>Readmission probability</small>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Risk Thresholds:**")
            st.markdown("- 🟢 < 30% — Low risk")
            st.markdown("- 🟡 30–50% — Moderate risk")
            st.markdown("- 🔴 > 50% — High risk")

        with col_res2:
            # Risk gauge bar
            fig, ax = plt.subplots(figsize=(7, 1.8))
            ax.barh([""], [100], color="#e0e0e0", height=0.5)
            color = "#E05C5C" if proba >= 0.5 else "#6AAB8E" if proba < 0.3 else "#f39c12"
            ax.barh([""], [risk_pct], color=color, height=0.5)
            ax.axvline(50, color="#333", linestyle="--", linewidth=1.5, alpha=0.6)
            ax.set_xlim(0, 100)
            ax.set_xlabel("Readmission Probability (%)")
            ax.set_title(f"Risk Score: {risk_pct:.1f}%", fontsize=13, fontweight="bold")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_yticks([])
            st.pyplot(fig)
            plt.close()

            # Key risk factors
            st.markdown("**Key factors in this prediction:**")
            factors = []
            if num_inpatient >= 2: factors.append("🔴 High prior inpatient visits")
            if num_diagnoses >= 9:  factors.append("🔴 Many comorbid diagnoses")
            if insulin != "No":     factors.append("🟡 Insulin prescribed")
            if time_in_hospital >= 7: factors.append("🟡 Long hospital stay")
            if num_emergency >= 1:  factors.append("🟡 Prior emergency visits")
            if age >= 75:           factors.append("🟡 Age ≥ 75")
            if not factors:         factors.append("🟢 No major risk flags identified")
            for f in factors:
                st.markdown(f"- {f}")


# ══════════════════════════════════════════════════════════════════════════
# PAGE 3: DATA ANALYTICS
# ══════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Analytics":
    st.markdown('<p class="main-header">📊 Data Analytics</p>', unsafe_allow_html=True)

    df = load_data()
    if df is None:
        st.error("⚠️ Processed data not found. Run the cleaning + feature scripts first.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(["Distribution Analysis", "Readmission Patterns", "Correlation"])

    with tab1:
        st.markdown('<p class="section-title">Feature Distributions</p>', unsafe_allow_html=True)

        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        num_cols = [c for c in num_cols if c != "readmitted"]
        selected = st.selectbox("Select feature", num_cols[:20])

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Left: overall distribution
        axes[0].hist(df[selected].dropna(), bins=30, color="#5B8DB8", alpha=0.8, edgecolor="white")
        axes[0].set_title(f"Distribution of {selected}")
        axes[0].set_xlabel(selected)
        axes[0].set_ylabel("Count")

        # Right: split by readmission
        for val, color, label in [(0, "#5B8DB8", "Not Readmitted"), (1, "#E05C5C", "Readmitted")]:
            axes[1].hist(df[df["readmitted"] == val][selected].dropna(),
                         bins=25, alpha=0.6, color=color, label=label, density=True)
        axes[1].set_title(f"{selected} by Readmission Status")
        axes[1].legend()

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.dataframe(df[selected].describe().round(2).to_frame().T, use_container_width=True)

    with tab2:
        st.markdown('<p class="section-title">Readmission Patterns</p>', unsafe_allow_html=True)

        group_col = st.selectbox(
            "Group by",
            [c for c in ["age", "gender", "race", "time_in_hospital",
                          "number_inpatient", "number_diagnoses"]
             if c in df.columns]
        )

        rates = df.groupby(group_col)["readmitted"].agg(["mean", "count"]).reset_index()
        rates.columns = [group_col, "readmission_rate", "patient_count"]
        rates = rates.sort_values("readmission_rate", ascending=False)

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(rates[group_col].astype(str), rates["readmission_rate"] * 100,
                      color="#E05C5C", alpha=0.82, edgecolor="white")
        for bar, val in zip(bars, rates["readmission_rate"] * 100):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
        ax.set_title(f"30-Day Readmission Rate by {group_col}", fontsize=13, fontweight="bold")
        ax.set_xlabel(group_col)
        ax.set_ylabel("Readmission Rate (%)")
        plt.xticks(rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.dataframe(rates, use_container_width=True)

    with tab3:
        st.markdown('<p class="section-title">Correlation with Readmission</p>', unsafe_allow_html=True)

        num_df = df.select_dtypes(include=np.number)
        corr   = num_df.corr()["readmitted"].drop("readmitted").sort_values()

        fig, ax = plt.subplots(figsize=(8, max(6, len(corr) * 0.25)))
        colors = ["#E05C5C" if v > 0 else "#5B8DB8" for v in corr.values]
        ax.barh(corr.index, corr.values, color=colors, alpha=0.8, edgecolor="white")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title("Feature Correlation with Readmission Target", fontsize=13, fontweight="bold")
        ax.set_xlabel("Pearson Correlation")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ══════════════════════════════════════════════════════════════════════════
# PAGE 4: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.markdown('<p class="main-header">📈 Model Performance</p>', unsafe_allow_html=True)

    fig_dir = "reports/figures"
    if not os.path.exists(fig_dir):
        st.error("⚠️ No figures found. Run the training pipeline first.")
        st.stop()

    # Show key model plots
    plot_map = {
        "ROC Curves":           "08_roc_curves.png",
        "Model Comparison":     "10_model_comparison.png",
        "Feature Importance":   "11_feature_importance.png",
        "SHAP Summary":         "12_shap_summary.png",
        "SHAP Bar Chart":       "13_shap_bar.png",
        "SHAP Waterfall":       "14_shap_waterfall.png",
    }

    available = {k: v for k, v in plot_map.items()
                 if os.path.exists(os.path.join(fig_dir, v))}

    if not available:
        st.warning("No model plots found yet. Run src/model_training.py and src/explainability.py first.")
    else:
        selected_plot = st.selectbox("Select visualization", list(available.keys()))
        img_path = os.path.join(fig_dir, available[selected_plot])
        st.image(img_path, use_column_width=True)

        # Confusion matrices
        st.markdown("---")
        st.markdown('<p class="section-title">Confusion Matrices</p>', unsafe_allow_html=True)
        cm_files = [f for f in os.listdir(fig_dir) if f.startswith("09_confusion")]
        if cm_files:
            cols = st.columns(len(cm_files))
            for col, fname in zip(cols, sorted(cm_files)):
                with col:
                    st.image(os.path.join(fig_dir, fname),
                             caption=fname.replace("09_confusion_", "").replace(".png", "").replace("_", " ").title(),
                             use_column_width=True)

    # Model interpretation guide
    st.markdown("---")
    st.markdown('<p class="section-title">📖 How to Read These Results</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **ROC-AUC Score**
        - Measures model's ability to distinguish classes
        - 0.5 = random guessing, 1.0 = perfect
        - Healthcare benchmark: > 0.75 is good

        **Precision-Recall**
        - Better for imbalanced datasets like this one
        - Focus on recall (catching true readmissions)
        """)
    with col2:
        st.markdown("""
        **SHAP Values**
        - Red bars = push prediction toward readmission
        - Blue bars = push prediction away from readmission
        - Higher |SHAP| = more important feature

        **Confusion Matrix**
        - Top-left: Correctly predicted no readmission
        - Bottom-right: Correctly predicted readmission
        """)
