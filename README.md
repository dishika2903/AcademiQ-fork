# AcademiQ: Student Performance Prediction System

**AcademiQ** is a clean, academically defensible Machine Learning project built on the **Student Performance Factors** dataset (`6,607` records). Using **19 behavioral, lifestyle, and contextual student attributes**, it provides:

1. **Performance Tier Classification:** Categorizes students into **Developing**, **Proficient**, or **Advanced** using **Logistic Regression**, **Decision Tree**, and **Random Forest**.
2. **Exam Score Regression:** Predicts continuous examination scores (`0–100`) using **Simple Linear Regression** and **Multiple Linear Regression**.

All preprocessing, threshold derivation, dimensionality reduction (PCA), and model evaluations are strictly leakage-free and backed by an executed **50-case model test report** and **11-case system test suite**.

---

## 1. Dataset Overview

- **Source:** `data/raw/Student Performance Factors.csv` (`6,607` student records × `20` columns)
- **Split:** `80:20` train-test split (`5,285` training / `1,322` held-out test, `random_state=42`)
- **Predictor Features (`19`):**
  - *Academic Habits (`4`):* `Hours_Studied`, `Attendance`, `Previous_Scores`, `Tutoring_Sessions`
  - *Lifestyle & Health (`3`):* `Sleep_Hours`, `Physical_Activity`, `Extracurricular_Activities`
  - *Contextual & Demographic (`12`):* `Parental_Involvement`, `Access_to_Resources`, `Motivation_Level`, `Internet_Access`, `Family_Income`, `Teacher_Quality`, `School_Type`, `Peer_Influence`, `Learning_Disabilities`, `Parental_Education_Level`, `Distance_from_Home`, `Gender`
- **Data Cleaning:**
  - `0` duplicate rows found.
  - `235` missing categorical cells (`Teacher_Quality`: 78, `Parental_Education_Level`: 90, `Distance_from_Home`: 67) handled using training-fitted mode imputation.
  - `1` recorded score outlier (`Exam_Score = 101`) capped to `100` before splitting.

---

## 2. Target Categories & Thresholds

Performance tiers are derived **after** splitting using empirical tertiles (`33.3%` and `66.7%`) calculated **strictly on training `Exam_Score` values** (`n = 5,285`):

| Performance Tier | Score Rule | Train Count (`n = 5,285`) | Test Count (`n = 1,322`) |
|---|---|---:|---:|
| **Developing** | `Exam_Score <= 66.0` | 2,315 (43.80%) | 567 (42.89%) |
| **Proficient** | `66.0 < Exam_Score <= 69.0` | 1,693 (32.03%) | 407 (30.79%) |
| **Advanced** | `Exam_Score > 69.0` | 1,277 (24.16%) | 348 (26.32%) |

> **Leakage Prevention:** `Exam_Score` is strictly excluded from all 19 input features, and tier thresholds are never computed using test-set scores.

---

## 3. Preprocessing Pipeline

All transformations are encapsulated in a scikit-learn `ColumnTransformer` (`models/saved_models/preprocessor.pkl`) fitted **on training data only**:
- **Numerical Features (`6`):** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical Features (`13`):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
- **Result:** `40` clean encoded features with `0` missing values.

---

## 4. Model Results

### A. Classification Models (Held-Out Test `n = 1,322` & 5-Fold Stratified CV `n = 5,285`)
Macro averaging is used for Precision, Recall, and F1-Score so all three classes are weighted equally.

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | 5-Fold CV Accuracy | 5-Fold CV Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Champion)** | **0.9690** | **0.9687** | **0.9674** | **0.9680** | **0.9640 ± 0.0044** | **0.9621 ± 0.0042** |
| Random Forest | 0.8200 | 0.8261 | 0.8057 | 0.8134 | 0.8079 ± 0.0110 | 0.7962 ± 0.0108 |
| Decision Tree | 0.7088 | 0.6985 | 0.6976 | 0.6980 | 0.6874 ± 0.0189 | 0.6737 ± 0.0189 |

### B. Regression Models (Held-Out Test `n = 1,322` & 5-Fold CV `n = 5,285`)

| Model | Test MAE | Test MSE | Test RMSE | Test R² | 5-Fold CV RMSE | 5-Fold CV R² |
|---|---:|---:|---:|---:|---:|---:|
| Simple Linear Regression (`Hours_Studied` only) | 2.4476 | 10.8560 | 3.2948 | 0.2320 | 3.5241 | 0.1913 |
| **Multiple Linear Regression (All 19 features)** | **0.4523** | **3.2560** | **1.8044** | **0.7697** | **2.0874** | **0.7159** |

---

## 5. PCA & Feature Ablation

- **PCA (Principal Component Analysis):** Fitted on standardized training data only. **25 principal components** retain **95.44%** cumulative explained variance. Because PCA is unsupervised, Test Macro F1 drops after PCA across all classifiers (Logistic Regression: `0.9680 → 0.7790`; Random Forest: `0.8134 → 0.7079`; Decision Tree: `0.6980 → 0.6293`), confirming original features perform best.
- **Feature Ablation:** Removing `Attendance` from Logistic Regression drops Accuracy by **`-41.68%`** (`0.5522`); removing `Hours_Studied` drops Accuracy by **`-28.06%`** (`0.6884`); removing the `Academic Habits` group drops Accuracy by **`-50.91%`** (`0.4599`). Removing `Sleep_Hours`, `School_Type`, and `Gender` leaves Accuracy unchanged (`0.9690`).

---

## 6. Project Testing & Validation

- **System & Pipeline Tests (`tests/test_academiq.py`):** **`11 / 11` PASSED** (`reports/project_test_report.csv`, `reports/test_cases_used.csv`).
- **50-Case Multi-Scenario Model Test Report (`tests/generate_model_test_report.py`):** **`47 / 50` PASSED** (`reports/model_test_report.csv`, `reports/model_test_cases.csv`) across held-out `Developing`/`Proficient`/`Advanced` students, imputed missing-value rows, extreme score outliers, boundary min/max inputs, and invalid/missing input validation checks.

---

## 7. Repository Structure

```
AcademiQ/
├── data/
│   ├── raw/                        # Original dataset (Student Performance Factors.csv)
│   └── processed/                  # train_cleaned.csv, test_cleaned.csv, train/test_preprocessed.csv
├── notebooks/
│   └── AcademiQ_Classification.ipynb
├── models/
│   └── saved_models/               # preprocessor.pkl, 4 classification .pkl, 2 regression .pkl
├── results/
│   ├── model_comparison.csv        # Classification test & CV metrics
│   ├── model_cv_comparison.csv
│   ├── classification_reports.txt
│   ├── regression_comparison.csv   # Regression test & CV metrics
│   ├── regression_cv_comparison.csv
│   ├── actual_vs_predicted.png
│   ├── feature_correlation_heatmap.png
│   ├── feature_ablation.csv
│   ├── feature_ablation.png
│   ├── thresholds.csv
│   ├── confusion_matrices/
│   └── pca_results/
├── reports/
│   ├── model_test_cases.csv        # 50 test cases (all 19 inputs + required outputs)
│   ├── model_test_report.csv       # 50-case expected vs. actual model outputs
│   ├── project_test_report.csv     # 11-case system test execution report
│   └── test_cases_used.csv         # 11-case system test specifications
├── tests/
│   ├── test_academiq.py
│   └── generate_model_test_report.py
├── docs/
│   ├── PROJECT_DOCUMENTATION.md    # Complete technical documentation
│   └── VIVA_PREPARATION_GUIDE.md   # Layman glossary & evaluator viva Q&A
├── app.py                          # 7-section Streamlit web dashboard
├── streamlit_app.py                # Streamlit Cloud entrypoint
├── requirements.txt
└── README.md
```

---

## 8. How to Run

### 1. Setup Environment (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Notebook Pipeline
```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/AcademiQ_Classification.ipynb
```

### 3. Run Tests & Generate Reports
```powershell
python tests/test_academiq.py
python tests/generate_model_test_report.py
```

### 4. Launch the Streamlit Dashboard
```powershell
streamlit run app.py
```

Dashboard sections (`http://localhost:8501`):
1. **Home / Project Overview**
2. **Student Performance Prediction** (Classification Tier + Regression Score)
3. **Model Performance Comparison** (Classification + Regression)
4. **Confusion Matrix**
5. **PCA Analysis**
6. **Feature Ablation Results**
7. **Test Report & Test Cases** (50-case Model Report + 11-case System Report)

---

## 9. Documentation & Viva Preparation

- Technical Documentation: [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md)
- Layman Glossary & Viva Q&A: [docs/VIVA_PREPARATION_GUIDE.md](docs/VIVA_PREPARATION_GUIDE.md)
