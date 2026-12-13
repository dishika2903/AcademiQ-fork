# AcademiQ: Student Performance Prediction (Classification & Regression)

AcademiQ is a clean, interpretable Machine Learning project that predicts both a student's **performance tier** (**Developing**, **Proficient**, or **Advanced** via Classification) and their **continuous examination score** (`0–100` via Regression) from behavioral, lifestyle, and contextual attributes.

---

## 1. Project Objective

- **Classification:** Classify students into three performance categories (`Developing`, `Proficient`, `Advanced`) using **19 predictor features** without including `Exam_Score` in inputs.
- **Regression:** Predict continuous `Exam_Score` (`0–100`) on the exact same `80:20` split using **Simple Linear Regression** and **Multiple Linear Regression**.

---

## 2. Dataset Description

- **Source:** `data/raw/Student Performance Factors.csv`
- **Size:** 6,607 student records × 20 columns (`5,285` training / `1,322` held-out test)
- **Predictor Features (19):**
  - *Academic Habits (4):* `Hours_Studied`, `Attendance`, `Previous_Scores`, `Tutoring_Sessions`
  - *Lifestyle & Health (3):* `Sleep_Hours`, `Physical_Activity`, `Extracurricular_Activities`
  - *Contextual & Demographic (12):* `Parental_Involvement`, `Access_to_Resources`, `Motivation_Level`, `Internet_Access`, `Family_Income`, `Teacher_Quality`, `School_Type`, `Peer_Influence`, `Learning_Disabilities`, `Parental_Education_Level`, `Distance_from_Home`, `Gender`
- **Data Quality:** `0` duplicate rows; `235` missing categorical cells (`Teacher_Quality`: 78, `Parental_Education_Level`: 90, `Distance_from_Home`: 67); `1` recorded score outlier (`Exam_Score = 101`) capped to `100`.

---

## 3. Target Categories & Thresholds

Target labels (`Performance_Category`) are derived **after** the 80:20 train-test split using tertiles computed **strictly on training `Exam_Score` values** (`n = 5,285`):

| Category | Score Rule | Train Count (`n = 5,285`) | Test Count (`n = 1,322`) |
|---|---|---:|---:|
| **Developing** | `Exam_Score <= 66.0` | 2,315 (43.80%) | 567 (42.89%) |
| **Proficient** | `66.0 < Exam_Score <= 69.0` | 1,693 (32.03%) | 407 (30.79%) |
| **Advanced** | `Exam_Score > 69.0` | 1,277 (24.16%) | 348 (26.32%) |

> **Note:** These cutoffs are empirical training-score tertiles (for balanced 3-class evaluation), not externally validated institutional grading rules. `Exam_Score` is strictly excluded from all model inputs.

---

## 4. Preprocessing Steps

All preprocessing is encapsulated in a scikit-learn `ColumnTransformer` fitted **on training data only**:
1. **Duplicate & Bound Check:** Remove duplicates (`0` found) and enforce `Exam_Score <= 100`.
2. **80:20 Split:** `train_test_split(..., test_size=0.20, random_state=42)` before threshold calculation or scaling.
3. **Numerical Features (6):** Median imputation (`SimpleImputer(strategy="median")`) + `StandardScaler()`.
4. **Categorical Features (13):** Mode imputation (`SimpleImputer(strategy="most_frequent")`) + `OneHotEncoder(handle_unknown="ignore")`, producing 40 encoded features.

---

## 5. Classification Algorithms & Evaluation

Three syllabus classifiers are trained on the same split and evaluated using **Accuracy**, **Macro Precision**, **Macro Recall**, **Macro F1-Score** (macro averaging weights all three classes equally), **5-Fold Stratified Cross-Validation**, and **3×3 Confusion Matrices**:

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | 5-Fold CV Accuracy | 5-Fold CV Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Champion)** | **0.9690** | **0.9687** | **0.9674** | **0.9680** | **0.9640 ± 0.0044** | **0.9621 ± 0.0042** |
| Random Forest | 0.8200 | 0.8261 | 0.8057 | 0.8134 | 0.8079 ± 0.0110 | 0.7962 ± 0.0108 |
| Decision Tree | 0.7088 | 0.6985 | 0.6976 | 0.6980 | 0.6874 ± 0.0189 | 0.6737 ± 0.0189 |

**Why Logistic Regression Wins:** The relationship between student predictors and underlying exam performance in this dataset is predominantly linear and additive, so linear decision boundaries separate the three tiers cleanly, whereas axis-aligned tree splits lose precision near the narrow `Proficient` (`66–69`) boundaries.

### Continuous Score Prediction (Regression)

| Model | Test MAE | Test MSE | Test RMSE | Test R² | 5-Fold CV RMSE | 5-Fold CV R² |
|---|---:|---:|---:|---:|---:|---:|
| Simple Linear Regression (`Hours_Studied` only) | 2.4476 | 10.8560 | 3.2948 | 0.2320 | 3.5241 | 0.1913 |
| **Multiple Linear Regression (All 19 features)** | **0.4523** | **3.2560** | **1.8044** | **0.7697** | **2.0874** | **0.7159** |

---

## 6. PCA (Principal Component Analysis)

- Fitted `StandardScaler` + `PCA` strictly on the 40-column preprocessed training matrix.
- **25 principal components** are required to retain **95.0% cumulative explained variance** (`95.44%`).
- **Before vs. After PCA (Test Macro F1):**
  - Logistic Regression: `0.9680` → `0.7790`
  - Random Forest: `0.8134` → `0.7079`
  - Decision Tree: `0.6980` → `0.6293`
- **Conclusion:** PCA compresses feature space but is unsupervised (maximizing feature variance rather than class separation), so original-feature models remain superior.

---

## 7. Feature Ablation Analysis

Starting from the 19-feature Logistic Regression baseline (`Accuracy = 0.9690`, `Macro F1 = 0.9680`):
- Removing `Attendance` drops Accuracy by **`-41.68%`** (`0.5522`).
- Removing `Hours_Studied` drops Accuracy by **`-28.06%`** (`0.6884`).
- Removing the `Academic Habits` group (4 features) drops Accuracy by **`-50.91%`** (`0.4599`).
- Removing `Sleep_Hours`, `School_Type`, and `Gender` together leaves Accuracy unchanged (`0.9690`).

---

## 8. Project Structure

```
AcademiQ/
├── data/
│   ├── raw/                        # Original dataset (Student Performance Factors.csv)
│   └── processed/                  # train_cleaned.csv, test_cleaned.csv, train/test_preprocessed.csv
├── notebooks/
│   └── AcademiQ_Classification.ipynb
├── models/
│   └── saved_models/               # preprocessor.pkl, logistic_regression.pkl, decision_tree.pkl, random_forest.pkl, pca_logistic_regression.pkl
├── results/
│   ├── model_comparison.csv
│   ├── model_cv_comparison.csv
│   ├── classification_reports.txt
│   ├── thresholds.csv
│   ├── feature_correlation_heatmap.png
│   ├── feature_ablation.csv
│   ├── confusion_matrices/
│   └── pca_results/
├── docs/
│   ├── PROJECT_DOCUMENTATION.md    # Complete technical project documentation
│   └── VIVA_PREPARATION_GUIDE.md   # Layman glossary & evaluator viva Q&A
├── reports/
│   ├── model_test_cases.csv        # 50 multi-scenario test cases (all 19 inputs + required outputs)
│   ├── model_test_report.csv       # 50-case expected vs. actual model output report
│   ├── project_test_report.csv     # 11-case system & pipeline test execution report
│   └── test_cases_used.csv         # 11-case system test specifications
├── tests/
│   └── test_academiq.py
├── app.py
├── requirements.txt
└── README.md
```

---

## 9. How to Run the Project

### Setup Environment (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### Run End-to-End Pipeline Notebook
Execute `notebooks/AcademiQ_Classification.ipynb` top-to-bottom in Jupyter or via:
```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/AcademiQ_Classification.ipynb
```

### Run Project Tests & Generate Test Report
```powershell
python tests/test_academiq.py
```
This executes all 10 test cases and writes actual results to `reports/project_test_report.csv`.

---

## 10. Launch the Streamlit Application

```powershell
streamlit run app.py
```
The dashboard opens at `http://localhost:8501` with 7 sections:
1. Home / Project Overview
2. Student Performance Prediction (Category + Regression Score)
3. Model Performance Comparison (Classification & Regression)
4. Confusion Matrix
5. PCA Analysis
6. Feature Ablation Results
7. Test Report & Test Cases
