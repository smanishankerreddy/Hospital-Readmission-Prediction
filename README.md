# 🏥 Hospital Readmission Prediction — Complete Data Science Project

## 📁 Project Structure
```
hospital_readmission/
│
├── data/
│   ├── raw/                  ← Place downloaded CSV files here
│   └── processed/            ← Auto-generated cleaned data
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_explainability.ipynb
│
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluation.py
│   └── explainability.py
│
├── models/                   ← Saved trained models (.pkl)
├── reports/
│   └── figures/              ← All saved plots/charts
│
├── app/
│   └── streamlit_app.py      ← Interactive dashboard
│
├── requirements.txt
└── README.md
```

---

## 📥 How to Get the Dataset

1. Go to: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
2. Click **Download**
3. Extract the zip — you'll get two files:
   - `diabetic_data.csv`  ← main dataset (101,766 rows, 50 columns)
   - `IDs_mapping.csv`    ← maps numeric codes to labels
4. Place **both files** inside the `data/raw/` folder

---

## ⚙️ Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run notebooks in order (01 → 05)
jupyter notebook

# 4. Launch the dashboard
streamlit run app/streamlit_app.py
```

---

## 🎯 Project Goal
Predict whether a diabetic patient will be **readmitted within 30 days** of discharge.
This is a **binary classification** problem with class imbalance (~11% positive class).

---

## 📊 Steps Covered
| Step | Description |
|------|-------------|
| 1 | Data Cleaning — handle missing values, duplicates, bad rows |
| 2 | EDA — distributions, correlations, readmission patterns |
| 3 | Feature Engineering — ICD-9 grouping, new features |
| 4 | Modeling — Logistic Regression, Random Forest, XGBoost |
| 5 | Explainability — SHAP values, feature importance |
| 6 | Dashboard — Streamlit interactive app |
