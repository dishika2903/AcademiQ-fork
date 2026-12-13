# AcademiQ — Viva Preparation Guide (With Layman Explanations)

This guide is designed so you can explain **every concept, number, and design choice** in AcademiQ clearly during your academic evaluation — even if the evaluator asks tough follow-up questions.

---

## Part 0: Detailed End-to-End Project Workflow

If the evaluator asks **"Walk me through the complete workflow of your project from start to finish"**, follow these 7 steps in order:

```
[1. Raw Dataset: Student Performance Factors.csv (6,607 rows x 20 cols)]
                                │
                                ▼
[2. Data Cleaning & EDA]
   - Check duplicates (0 found) & missing values (235 categorical cells).
   - Cap 1 score outlier (Exam_Score 101 -> 100).
   - Plot Feature Correlation Heatmap (numerical features only, r in [-1, +1]).
                                │
                                ▼
[3. Leakage-Safe 80:20 Split & Target Derivation]
   - Drop Exam_Score from predictors X (keep 19 features).
   - Split BEFORE any fitting: 5,285 Training / 1,322 Held-Out Test.
   - Compute tertiles on Training scores ONLY:
     * Developing: <= 66.0  |  Proficient: 66.0 < x <= 69.0  |  Advanced: > 69.0
                                │
                                ▼
[4. Preprocessing Pipeline (Fitted on Training Data Only)]
   - 6 Numerical features  -> Median Imputer + StandardScaler
   - 13 Categorical features -> Mode Imputer + OneHotEncoder (handle_unknown="ignore")
   - Produces 40 clean encoded features; saved as models/saved_models/preprocessor.pkl
                                │
                ┌───────────────┴───────────────┐
                ▼                               ▼
[5A. Classification Branch]        [5B. Regression Branch]
 - Logistic Regression (96.90% Acc) - Simple Linear Regression (Hours_Studied: R²=0.23)
 - Random Forest (82.00% Acc)       - Multiple Linear Regression (All 19: R²=0.77, MAE=0.45)
 - Decision Tree (70.88% Acc)       - Saved: simple_linear & multiple_linear .pkl
 - 5-Fold Stratified CV & 3x3 CM    - 5-Fold CV & Actual vs Predicted Residual Plot
                │                               │
                └───────────────┬───────────────┘
                                ▼
[6. Supporting Experiments (In AcademiQ_Classification.ipynb)]
   - PCA: 25 components retain 95.44% variance; Macro F1 drops (0.968 -> 0.779) -> keep original features.
   - Feature Ablation: Removing Attendance drops Acc by -41.68%; Hours_Studied by -28.06%.
                                │
                                ▼
[7. Testing, Validation & Streamlit Deployment]
   - 11/11 System & UI tests pass (tests/test_academiq.py -> reports/project_test_report.csv).
   - 50-Case Model Test Report (47/50 pass -> reports/model_test_report.csv).
   - 7-Section Streamlit App (app.py) serving live Classification + Regression predictions.
```

### Step-by-Step Explanation (What Happens at Each Stage)

1. **Step 1 — Data Loading (`data/raw/Student Performance Factors.csv`):**
   - Loads `6,607` student records with `19` input features (study habits, attendance, sleep, parental involvement, resources, etc.) and `1` target column (`Exam_Score`).
2. **Step 2 — Exploratory Data Analysis & Hygiene:**
   - Checks for duplicate rows (`0` found) and missing cells (`235` total across `Teacher_Quality`, `Parental_Education_Level`, and `Distance_from_Home`).
   - Fixes `1` impossible score (`101` → `100`) so all scores stay on a valid `0–100` scale.
   - Generates `results/feature_correlation_heatmap.png` to inspect linear relationships among numerical features (clearly labelled so it is never confused with a confusion matrix).
3. **Step 3 — Splitting & Target Creation (Zero Leakage):**
   - Separates `X` (`19` predictors) from `Exam_Score` so the model never sees the exam score during prediction.
   - Splits `80:20` (`5,285` train / `1,322` test) **first**, then computes the `33.3%` (`66.0`) and `66.7%` (`69.0`) percentiles **strictly on the training scores** to create `Developing`, `Proficient`, and `Advanced` labels.
4. **Step 4 — Preprocessing (`preprocessor.pkl`):**
   - Fits median imputation + `StandardScaler` on the `6` numerical columns and mode imputation + `OneHotEncoder` on the `13` categorical columns **using training data only**, then transforms both train and test sets (`40` encoded features, `0` missing values) and saves `data/processed/*.csv`.
5. **Step 5 — Model Training & Evaluation:**
   - **Classification:** Trains `LogisticRegression`, `DecisionTreeClassifier`, and `RandomForestClassifier` inside scikit-learn `Pipeline` objects; evaluates Accuracy, Macro Precision, Macro Recall, Macro F1, 5-Fold Stratified CV, and `3×3` Confusion Matrices. **Logistic Regression wins** (`96.90%` test accuracy, `0.9680` Macro F1).
   - **Regression:** Trains `SimpleLinearRegression` (`Hours_Studied` baseline) and `MultipleLinearRegression` (all `19` features) on the exact same split; evaluates MAE, MSE, RMSE, R², and 5-Fold CV. **Multiple Linear Regression wins** (`MAE = 0.4523`, `RMSE = 1.8044`, `R² = 0.7697`).
6. **Step 6 — PCA & Feature Ablation:**
   - **PCA** compresses `40` features into `25` components (`95.44%` variance) on training data only, showing that unsupervised compression hurts classification (`0.9680 → 0.7790` Macro F1).
   - **Feature Ablation** removes individual features and feature groups from Logistic Regression, proving `Attendance` (`-41.68%` Acc) and `Hours_Studied` (`-28.06%` Acc) are the strongest drivers while `Sleep_Hours`, `School_Type`, and `Gender` have near-zero impact.
7. **Step 7 — Testing, Validation & Streamlit App (`app.py`):**
   - Runs `tests/test_academiq.py` (`11/11` system checks) and `tests/generate_model_test_report.py` (`50` real & edge-case inputs → `47/50` pass).
   - Launches `app.py` with 7 sections: Home, Live Prediction (Category + Score), Model Comparison, Confusion Matrix, PCA Analysis, Feature Ablation, and Testing & Validation.

---

## Part 1: Technical Terms Explained in Layman Language

### 1. Machine Learning, Classification, and Regression
- **Classification:** Sorting something into **named groups or buckets**.
  - *In AcademiQ:* Grouping a student into **Developing**, **Proficient**, or **Advanced** using **Logistic Regression**, **Decision Tree**, or **Random Forest**.
- **Regression:** Predicting an **exact number** on a continuous scale.
  - *In AcademiQ:* Predicting a student's numerical **Exam Score** (e.g., `68.45 out of 100`) using **Simple Linear Regression** or **Multiple Linear Regression**.

### 2. Train-Test Split (`80:20`)
- **Layman Meaning:** Imagine studying for an exam using 80% of practice questions (the **training set**), and locking the remaining 20% in a sealed envelope (the **test set**) to check how well you actually perform on **unseen** questions.
- *In AcademiQ:* Out of `6,607` students, `5,285` (`80%`) train the models and `1,322` (`20%`) are held out strictly for final evaluation.

### 3. Data Leakage
- **Layman Meaning:** Accidentally peeking at the exam answer key while studying. Your practice score looks amazing, but it's fake because you already saw the answers.
- *How AcademiQ avoids it:*
  1. `Exam_Score` is **never** included in the 19 input features.
  2. The `66` and `69` tier cutoffs are calculated **only** on the `5,285` training students.
  3. Missing-value imputation, scaling, and encoding are fitted **only** on the training data.

### 4. Preprocessing: Imputation, Scaling, and One-Hot Encoding
- **Missing-Value Imputation:** Filling blank cells sensibly instead of throwing away student records. We fill missing categories with the **most common training category (mode)** and missing numbers with the **middle value (median)**.
- **Feature Scaling (`StandardScaler`):** Putting features with different units (like Attendance `60–100%` vs. Tutoring `0–8`) onto a **common ruler** (mean `0`, standard deviation `1`) so larger numbers don't unfairly dominate models like Logistic Regression.
- **One-Hot Encoding:** Computers only do math on numbers, not words like `"High"`, `"Medium"`, `"Low"`. One-hot encoding turns each category into simple `0 / 1` yes-no switches (`40` columns total).

### 5. The Three Classification Models
- **Logistic Regression:** Draws **straight boundary lines (hyperplanes)** between the three tiers by giving each feature a positive or negative weight. Simple, fast, and gives calibrated probabilities.
- **Decision Tree:** Plays a game of **20 Questions** (`Is Attendance > 82%? -> Yes/No -> Is Hours_Studied > 22?`), splitting one feature at a time. Easy to visualize, but a single deep tree easily memorizes noise (**overfitting**).
- **Random Forest:** Builds **100 different Decision Trees** on random subsets of data/features and takes a **majority vote** to reduce overfitting.

### 6. The Two Regression Models
- **Simple Linear Regression:** Predicts `Exam_Score` using **only 1 input** (`Hours_Studied`). Like guessing someone's weight using only their height — misses too much information (`R² = 0.2320`).
- **Multiple Linear Regression:** Predicts `Exam_Score` using **all 19 inputs together**, adding up each factor's contribution (`R² = 0.7697`, `MAE = 0.45` points).

### 7. Classification Metrics & Confusion Matrix
- **Accuracy:** Out of 100 students, how many did the model put in the **right tier**? (`96.90%` for Logistic Regression).
- **Precision:** When the model says *"This student is Advanced"*, how often is it actually right?
- **Recall:** Out of all students who *truly* are Advanced, how many did the model successfully catch?
- **F1-Score:** The **balanced middle ground** (harmonic mean) between Precision and Recall.
- **Macro Averaging:** Calculates Precision/Recall/F1 for each of the 3 tiers separately and takes a simple average, so every tier counts equally regardless of size.
- **Confusion Matrix:** A **3×3 scoreboard table** showing where predictions landed: diagonal numbers = correct predictions; off-diagonal numbers = mistakes (e.g., predicting `Developing` when the true tier was `Proficient`).
- **Confusion Matrix vs. Correlation Heatmap:** A **Confusion Matrix** compares *predicted vs. actual categories* (counts of students). A **Feature Correlation Heatmap** (`results/feature_correlation_heatmap.png`) only shows how *input numbers move together* (from `-1` to `+1`) during data exploration — it is **not** a model accuracy chart.

### 8. Regression Metrics (Why "Accuracy %" Doesn't Apply)
- **Why no "Accuracy %" in Regression?** In regression, if a student's real score is `72` and the model predicts `71.8`, it's not "wrong" — it's off by `0.2` marks! So we measure **how close** the number is:
  - **MAE (Mean Absolute Error = `0.45` pts):** On average, predictions are off by **less than half a mark**.
  - **MSE (Mean Squared Error = `3.26`):** Average of squared errors (punishes big mistakes heavily).
  - **RMSE (Root Mean Squared Error = `1.80` pts):** Square root of MSE (back in score points). Higher than MAE because a few rare outlier students have big errors.
  - **R² (`0.7697`):** The model explains **~77% of the variation** in student exam scores (`0` = guessing the average, `1` = perfect).

### 9. Cross-Validation (`5-Fold CV`) & Overfitting
- **5-Fold Cross-Validation:** Instead of trusting one lucky split, we divide the `5,285` training students into 5 equal parts, train 5 times (each time holding out 1 part), and average the scores. If all 5 folds give similar results, the model is **reliable**.
- **Overfitting:** When a model **memorizes** the training data (gets `100%` on training) instead of learning general rules, so it fails on new students.
- **Underfitting:** When a model is **too simple** (like Simple Linear Regression with only `Hours_Studied`), so it performs poorly on both training and test data.

### 10. PCA (Principal Component Analysis) & Feature Ablation
- **PCA:** Compresses `40` correlated columns into `25` combined "super-features" (Principal Components) that capture **`95.44%`** of the variation in the inputs. Think of summarizing 40 survey questions into 25 combined themes.
- **Feature Ablation:** Testing **"what breaks if we remove this?"** — we remove one feature (like `Attendance`) or a group of features, retrain the model, and check how much Accuracy drops.

---

## Part 2: Top Evaluator Viva Questions & Crisp Answers

### Q1. Why did you include both Classification and Regression?
> *"Regression predicts the exact numerical score (`0–100`, with an average error of `0.45` points), while Classification assigns an actionable academic tier (`Developing`, `Proficient`, `Advanced`) with `96.90%` accuracy. Together, educators get both a precise score estimate and a clear risk/mastery category."*

### Q2. On what basis did you check that a given input should produce a given output?
> *"For our 50-case model test report (`reports/model_test_report.csv`), we used real students from the **held-out test set** (`1,322` students never seen during training). Their actual `Exam_Score` and actual tier act as the ground truth. For synthetic boundary/invalid inputs, we verify that min/max bounds produce valid predictions and out-of-range/missing inputs are rejected by validation."*

### Q3. Where did the thresholds `66` and `69` come from?
> *"They are the empirical **tertiles (33.3rd and 66.7th percentiles)** of `Exam_Score` calculated strictly on the training set (`5,285` students). They divide students into three reasonably balanced groups (`~44% / ~32% / ~24%`) without peeking at test data. We explicitly document that they are statistical quantiles, not official university pass/fail cutoffs."*

### Q4. Why did Logistic Regression (`96.90%`) beat Random Forest (`82.00%`) and Decision Tree (`70.88%`)?
> *"In this dataset, exam scores follow an approximately linear, additive relationship across features like `Attendance`, `Hours_Studied`, and `Previous_Scores`. That means the boundaries between `Developing`, `Proficient`, and `Advanced` are straight hyperplanes — which Logistic Regression learns directly. Decision Trees and Random Forests cut one feature at a time at right angles, so they struggle to approximate diagonal linear boundaries, especially in the narrow `Proficient` (`66–69`) middle band."*

### Q5. Why did PCA reduce accuracy (`96.80% → 77.90%` Macro F1) instead of improving it?
> *"Because PCA is **unsupervised** — it compresses features to preserve maximum input variance (`X`), without looking at the target (`y`). Even when keeping `95.44%` of input variance (`25` components), it discards small linear directions that are critical for separating the `66` and `69` score boundaries. That proves our original-feature model is better."*

### Q6. Why didn't you use ANOVA or `SelectKBest`?
> *"Classical ANOVA is used in research to compare group means, not to train a predictive pipeline, and `SelectKBest(f_regression)` only checks one feature at a time and ignores combined effects. Instead, we used **Feature Ablation** — directly removing features from the trained model and measuring the real drop in Accuracy and F1-score."*

### Q7. Why is Regression RMSE (`1.80`) four times larger than MAE (`0.45`)?
> *"MAE treats all errors equally, showing that the typical prediction is within half a point (`0.45`). RMSE squares errors before averaging, so a tiny handful of extreme outlier students (~`0.5%` of data whose actual score is `88–98` despite average inputs) disproportionately pull RMSE up to `1.80`."*

### Q8. Why did `3` out of `50` cases fail in your 50-case test report?
> *"We report honest, unfiltered results: `47 / 50` passed. Two failures (`MTC-40`, `MTC-41`) are extreme high-score outlier students (`89` and `88`) whose recorded habits predict `~61–68`, showing the natural limit of observational data. The third (`MTC-32`) is a boundary case (`70.0` actual vs `69.24` predicted, just `0.76` points from the `69.0` cutoff)."*

### Q9. How did you prevent data leakage?
> *"We split the data `80:20` first, dropped `Exam_Score` from all input matrices, calculated tier thresholds only on training scores, and wrapped imputation, scaling, one-hot encoding, and PCA inside scikit-learn `Pipeline` objects fitted strictly on training data (and inside each fold during 5-fold cross-validation)."*

### Q10. What are the main limitations of AcademiQ?
> *"1) Predictions reflect historical statistical associations, not causal proof. 2) Unmeasured factors (like exam-day health or intrinsic motivation) explain rare outlier scores. 3) Tier thresholds (`66` and `69`) are dataset-specific tertiles, not universal grading standards."*
