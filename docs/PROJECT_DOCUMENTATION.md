# AcademiQ — Complete Project Documentation

## 1. Project Overview

**AcademiQ** is an academic Machine Learning system built on the **Student Performance Factors** dataset (`6,607` student records). It solves two complementary prediction tasks using **19 behavioral, lifestyle, and contextual student attributes**:

1. **Classification (Primary Tier Prediction):** Predicts whether a student belongs to the **Developing**, **Proficient**, or **Advanced** performance tier using **Logistic Regression**, **Decision Tree**, and **Random Forest**.
2. **Regression (Continuous Score Prediction):** Predicts a student's numerical **Exam Score** (`0–100` scale) using **Simple Linear Regression** and **Multiple Linear Regression**.

The project emphasizes **zero data leakage**, **model interpretability**, **honest validation** (held-out test set + 5-fold cross-validation + 50-case scenario test report), and a **clean 7-section Streamlit dashboard**.

---

## 2. Dataset & Target Definition

- **Source File:** `data/raw/Student Performance Factors.csv` (`6,607` rows × `20` columns).
- **Predictor Features (`19`):**
  - *Numerical (`6`):* `Hours_Studied` (1–44), `Attendance` (60–100%), `Sleep_Hours` (4–10), `Previous_Scores` (50–100), `Tutoring_Sessions` (0–8), `Physical_Activity` (0–6).
  - *Categorical (`13`):* `Parental_Involvement`, `Access_to_Resources`, `Extracurricular_Activities`, `Motivation_Level`, `Internet_Access`, `Family_Income`, `Teacher_Quality`, `School_Type`, `Peer_Influence`, `Learning_Disabilities`, `Parental_Education_Level`, `Distance_from_Home`, `Gender`.
- **Data Quality Checks:**
  - `0` duplicate rows found.
  - `235` missing values confined to 3 categorical columns (`Teacher_Quality`: 78, `Parental_Education_Level`: 90, `Distance_from_Home`: 67).
  - `1` target score outlier (`Exam_Score = 101`) capped to `100` to respect the `0–100` grade scale.
- **Target Categories (Derived Strictly on Training Scores):**
  After the `80:20` train-test split, tertile cutoffs (`33.3%` and `66.7%`) were computed **on `y_train_score` only** (`66.0` and `69.0`) and applied identically to `y_test_score`:
  - **Developing:** `Exam_Score <= 66.0` (`2,315` train / `567` test)
  - **Proficient:** `66.0 < Exam_Score <= 69.0` (`1,693` train / `407` test)
  - **Advanced:** `Exam_Score > 69.0` (`1,277` train / `348` test)
- **Strict Leakage Guard:** `Exam_Score` is removed from `X_train` and `X_test` before preprocessing or training.

---

## 3. Preprocessing Pipeline

All preprocessing is encapsulated in a scikit-learn `ColumnTransformer` (`models/saved_models/preprocessor.pkl`) fitted **strictly on `X_train` (`5,285` rows)**:
1. **Split First:** `train_test_split(X, y_score, test_size=0.20, random_state=42)` → `5,285` train / `1,322` test.
2. **Numerical Pipeline (`6` columns):** `SimpleImputer(strategy="median")` → `StandardScaler()`.
3. **Categorical Pipeline (`13` columns):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
4. **Encoded Output:** `40` clean numerical/binary features with `0` missing values.

Processed datasets are saved in `data/processed/` (`train_cleaned.csv`, `test_cleaned.csv`, `train_preprocessed.csv`, `test_preprocessed.csv`).

---

## 4. Models & Verified Performance

### A. Classification Models (Held-Out Test `n = 1,322` & 5-Fold Stratified CV `n = 5,285`)
Macro averaging is used for Precision, Recall, and F1-Score so all three classes (`Developing`, `Proficient`, `Advanced`) carry equal weight.

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | 5-Fold CV Accuracy | 5-Fold CV Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Champion)** | **0.9690** | **0.9687** | **0.9674** | **0.9680** | **0.9640 ± 0.0044** | **0.9621 ± 0.0042** |
| Random Forest | 0.8200 | 0.8261 | 0.8057 | 0.8134 | 0.8079 ± 0.0110 | 0.7962 ± 0.0108 |
| Decision Tree | 0.7088 | 0.6985 | 0.6976 | 0.6980 | 0.6874 ± 0.0189 | 0.6737 ± 0.0189 |

- Saved artifacts: `models/saved_models/logistic_regression.pkl`, `decision_tree.pkl`, `random_forest.pkl`.
- Results & plots: `results/model_comparison.csv`, `results/model_cv_comparison.csv`, `results/classification_reports.txt`, `results/confusion_matrices/confusion_matrices.png`, `results/confusion_matrices/champion_confusion_matrix.png`.

### B. Regression Models (Held-Out Test `n = 1,322` & 5-Fold CV `n = 5,285`)

| Model | Test MAE | Test MSE | Test RMSE | Test R² | 5-Fold CV RMSE | 5-Fold CV R² |
|---|---:|---:|---:|---:|---:|---:|
| Simple Linear Regression (`Hours_Studied` only) | 2.4476 | 10.8560 | 3.2948 | 0.2320 | 3.5241 | 0.1913 |
| **Multiple Linear Regression (All 19 features)** | **0.4523** | **3.2560** | **1.8044** | **0.7697** | **2.0874** | **0.7159** |

- Saved artifacts: `models/saved_models/simple_linear_regression.pkl`, `multiple_linear_regression.pkl`.
- Results & plots: `results/regression_comparison.csv`, `results/regression_cv_comparison.csv`, `results/actual_vs_predicted.png`.

---

## 5. PCA & Feature Ablation Experiments

### A. PCA (Principal Component Analysis)
- Fitted `StandardScaler` + `PCA` **strictly on the 40-column training matrix**.
- **25 principal components** are required to retain **95.44%** cumulative explained variance (`>= 95%` criterion).
- **Test Macro F1 Before vs. After PCA:**
  - Logistic Regression: `0.9680 → 0.7790`
  - Random Forest: `0.8134 → 0.7079`
  - Decision Tree: `0.6980 → 0.6293`
- **Conclusion:** PCA compresses feature space but is unsupervised (maximizing feature variance rather than class separation), so original-feature models remain superior.

### B. Feature Ablation (Logistic Regression Baseline = `0.9690` Acc / `0.9680` Macro F1)
- Removing `Attendance` drops Accuracy by **`-41.68%`** (`0.5522`).
- Removing `Hours_Studied` drops Accuracy by **`-28.06%`** (`0.6884`).
- Removing the `Academic Habits` group (`4` features) drops Accuracy by **`-50.91%`** (`0.4599`).
- Removing `Access_to_Resources`, `Previous_Scores`, `Parental_Involvement`, or `Tutoring_Sessions` drops Accuracy by `7.7%–10.4%`.
- Removing `Sleep_Hours`, `School_Type`, and `Gender` together leaves Accuracy unchanged (`0.9690`).

---

## 6. Testing, Validation & Streamlit Application

- **System & Pipeline Tests (`tests/test_academiq.py` → `reports/project_test_report.csv`):** `11 / 11` passed (`TC-01` to `TC-11`), verifying dataset loading, missing-value handling, duplicate removal, leakage-free splits, all 6 saved models, invalid/boundary inputs, held-out metrics, and headless rendering of all 7 Streamlit sections.
- **50-Case Multi-Scenario Model Test Report (`tests/generate_model_test_report.py` → `reports/model_test_cases.csv` & `reports/model_test_report.csv`):** `47 / 50` passed across held-out `Developing`/`Proficient`/`Advanced` students, raw missing-value rows, extreme high-score outliers, min/max bounds, and invalid/missing inputs.
- **Streamlit App (`app.py`):** 7 clean sections — `Home / Project Overview`, `Student Performance Prediction` (outputs both predicted category + probabilities and predicted continuous exam score), `Model Performance Comparison`, `Confusion Matrix`, `PCA Analysis`, `Feature Ablation Results`, and `Test Report & Test Cases`.
