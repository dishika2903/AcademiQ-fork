"""
AcademiQ - Student Performance Classification Dashboard
Run with: streamlit run app.py
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models" / "saved_models"
RESULTS_DIR = PROJECT_ROOT / "results"

FEATURE_COLUMNS = [
    "Hours_Studied", "Attendance", "Parental_Involvement", "Access_to_Resources",
    "Extracurricular_Activities", "Sleep_Hours", "Previous_Scores", "Motivation_Level",
    "Internet_Access", "Tutoring_Sessions", "Family_Income", "Teacher_Quality",
    "School_Type", "Peer_Influence", "Physical_Activity", "Learning_Disabilities",
    "Parental_Education_Level", "Distance_from_Home", "Gender",
]

NUMERICAL_BOUNDS = {
    "Hours_Studied": (1, 44, 20),
    "Attendance": (60, 100, 80),
    "Sleep_Hours": (4, 10, 7),
    "Previous_Scores": (50, 100, 75),
    "Tutoring_Sessions": (0, 8, 1),
    "Physical_Activity": (0, 6, 3),
}

CATEGORICAL_OPTIONS = {
    "Parental_Involvement": ["Low", "Medium", "High"],
    "Access_to_Resources": ["Low", "Medium", "High"],
    "Extracurricular_Activities": ["No", "Yes"],
    "Motivation_Level": ["Low", "Medium", "High"],
    "Internet_Access": ["No", "Yes"],
    "Family_Income": ["Low", "Medium", "High"],
    "Teacher_Quality": ["Low", "Medium", "High"],
    "School_Type": ["Public", "Private"],
    "Peer_Influence": ["Negative", "Neutral", "Positive"],
    "Learning_Disabilities": ["No", "Yes"],
    "Parental_Education_Level": ["High School", "College", "Postgraduate"],
    "Distance_from_Home": ["Near", "Moderate", "Far"],
    "Gender": ["Male", "Female"],
}


def validate_student_input(data: dict) -> tuple[bool, str]:
    """Validate all 19 student input features against dataset schema and bounds."""
    missing_keys = [col for col in FEATURE_COLUMNS if col not in data or data[col] is None]
    if missing_keys:
        return False, f"Missing required feature(s): {', '.join(missing_keys)}"

    for col, (lo, hi, _) in NUMERICAL_BOUNDS.items():
        val = data[col]
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return False, f"{col} must be a number."
        if val < lo or val > hi:
            return False, f"{col} must be between {lo} and {hi} (got {val})."

    for col, opts in CATEGORICAL_OPTIONS.items():
        if data[col] not in opts:
            return False, f"{col} must be one of {opts} (got {data[col]})."

    return True, "Valid input"


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    clf_model = joblib.load(MODELS_DIR / "logistic_regression.pkl")
    reg_model = joblib.load(MODELS_DIR / "multiple_linear_regression.pkl")
    return preprocessor, clf_model, reg_model


st.set_page_config(page_title="AcademiQ Classification", layout="wide")

st.sidebar.title("AcademiQ")
st.sidebar.caption("Student Performance Classification")
section = st.sidebar.radio(
    "Navigation",
    [
        "Home / Project Overview",
        "Student Performance Prediction",
        "Model Performance Comparison",
        "Confusion Matrix",
        "PCA Analysis",
        "Feature Ablation Results",
        "Testing & Validation",
    ],
)

# -----------------------------------------------------------------------------
# 1. Home / Project Overview
# -----------------------------------------------------------------------------
if section == "Home / Project Overview":
    st.title("AcademiQ: Student Performance Prediction")
    st.write(
        "AcademiQ predicts both a student's **performance category** "
        "(**Developing**, **Proficient**, or **Advanced** via Classification) and their "
        "**continuous exam score** (0–100 via Multiple Linear Regression) using 19 behavioral, "
        "lifestyle, and contextual features from the Student Performance Factors dataset."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", "6,607")
    c2.metric("Input Features", "19")
    c3.metric("Train / Test Split", "5,285 / 1,322")
    c4.metric("Target Classes", "3")

    st.subheader("Target Performance Categories")
    thresh_path = RESULTS_DIR / "thresholds.csv"
    if thresh_path.exists():
        st.dataframe(pd.read_csv(thresh_path), width="stretch", hide_index=True)
    st.info(
        "Thresholds (<= 66.0, 66.0–69.0, > 69.0) are derived strictly from training-set "
        "Exam_Score tertiles. Exam_Score is never used as an input feature."
    )

    st.subheader("Workflow Summary")
    st.markdown(
        """
1. **Data Preprocessing:** Duplicate check, missing-value imputation (training median/mode), `StandardScaler`, and `OneHotEncoder` fitted on training data only.
2. **Classification Models:** Logistic Regression, Decision Tree, and Random Forest trained on the same 80:20 split.
3. **Regression Models:** Simple Linear Regression (`Hours_Studied`) and Multiple Linear Regression (all 19 features) for continuous `Exam_Score` prediction.
4. **PCA Experiment:** PCA retaining 95% cumulative variance compared against the original-feature baseline.
5. **Feature Ablation:** Measures the accuracy and Macro F1 impact of removing individual features or feature groups.
"""
    )

# -----------------------------------------------------------------------------
# 2. Student Performance Prediction
# -----------------------------------------------------------------------------
elif section == "Student Performance Prediction":
    st.title("Student Performance Prediction")
    st.write("Enter student attributes below to predict both the **Performance Category** (Logistic Regression) and **Exam Score** (Multiple Linear Regression).")

    try:
        preprocessor, clf_model, reg_model = load_artifacts()
    except FileNotFoundError:
        st.error("Saved model artifacts not found in models/saved_models/. Run notebooks/AcademiQ_Classification.ipynb first.")
        st.stop()

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        inputs = {}

        with col1:
            st.subheader("Academic & Lifestyle")
            inputs["Hours_Studied"] = st.slider("Hours Studied / week", *NUMERICAL_BOUNDS["Hours_Studied"])
            inputs["Attendance"] = st.slider("Attendance (%)", *NUMERICAL_BOUNDS["Attendance"])
            inputs["Previous_Scores"] = st.slider("Previous Scores", *NUMERICAL_BOUNDS["Previous_Scores"])
            inputs["Tutoring_Sessions"] = st.slider("Tutoring Sessions / month", *NUMERICAL_BOUNDS["Tutoring_Sessions"])
            inputs["Sleep_Hours"] = st.slider("Sleep Hours / night", *NUMERICAL_BOUNDS["Sleep_Hours"])
            inputs["Physical_Activity"] = st.slider("Physical Activity (hrs/week)", *NUMERICAL_BOUNDS["Physical_Activity"])
            inputs["Extracurricular_Activities"] = st.selectbox("Extracurricular Activities", CATEGORICAL_OPTIONS["Extracurricular_Activities"])
            inputs["Learning_Disabilities"] = st.selectbox("Learning Disabilities", CATEGORICAL_OPTIONS["Learning_Disabilities"])
            inputs["Internet_Access"] = st.selectbox("Internet Access", CATEGORICAL_OPTIONS["Internet_Access"])
            inputs["Gender"] = st.selectbox("Gender", CATEGORICAL_OPTIONS["Gender"])

        with col2:
            st.subheader("Family & School Context")
            inputs["Parental_Involvement"] = st.selectbox("Parental Involvement", CATEGORICAL_OPTIONS["Parental_Involvement"])
            inputs["Access_to_Resources"] = st.selectbox("Access to Resources", CATEGORICAL_OPTIONS["Access_to_Resources"])
            inputs["Motivation_Level"] = st.selectbox("Motivation Level", CATEGORICAL_OPTIONS["Motivation_Level"])
            inputs["Family_Income"] = st.selectbox("Family Income", CATEGORICAL_OPTIONS["Family_Income"])
            inputs["Teacher_Quality"] = st.selectbox("Teacher Quality", CATEGORICAL_OPTIONS["Teacher_Quality"])
            inputs["School_Type"] = st.selectbox("School Type", CATEGORICAL_OPTIONS["School_Type"])
            inputs["Peer_Influence"] = st.selectbox("Peer Influence", CATEGORICAL_OPTIONS["Peer_Influence"])
            inputs["Parental_Education_Level"] = st.selectbox("Parental Education Level", CATEGORICAL_OPTIONS["Parental_Education_Level"])
            inputs["Distance_from_Home"] = st.selectbox("Distance from Home", CATEGORICAL_OPTIONS["Distance_from_Home"])

        submitted = st.form_submit_button("Predict Performance Category")

    if submitted:
        is_valid, msg = validate_student_input(inputs)
        if not is_valid:
            st.error(msg)
        else:
            input_df = pd.DataFrame([inputs], columns=FEATURE_COLUMNS)
            # Verify saved preprocessor transforms cleanly, and predict via saved pipelines
            _ = preprocessor.transform(input_df)
            pred_label = str(clf_model.predict(input_df)[0])
            probs = clf_model.predict_proba(input_df)[0]
            classes = list(clf_model.classes_)
            prob_df = pd.DataFrame({"Category": classes, "Probability": probs}).sort_values("Probability", ascending=False)

            pred_score = float(reg_model.predict(input_df)[0])

            r1, r2 = st.columns(2)
            r1.metric("Predicted Performance Category", pred_label)
            r2.metric("Predicted Exam Score (Regression)", f"{pred_score:.2f} / 100")

            st.success(f"Predicted Category: **{pred_label}** | Predicted Score: **{pred_score:.2f} / 100**")
            st.dataframe(prob_df, width="stretch", hide_index=True)
            st.caption("Predictions represent statistical estimates from historical student data, not guaranteed academic outcomes.")

# -----------------------------------------------------------------------------
# 3. Model Performance Comparison
# -----------------------------------------------------------------------------
elif section == "Model Performance Comparison":
    st.title("Model Performance Comparison")
    st.write("Evaluation on held-out test set (`n = 1,322`) and 5-fold Stratified Cross-Validation (`n = 5,285`). Macro averaging gives equal weight to all three classes.")

    comp_path = RESULTS_DIR / "model_comparison.csv"
    cv_path = RESULTS_DIR / "model_cv_comparison.csv"
    rep_path = RESULTS_DIR / "classification_reports.txt"

    if comp_path.exists():
        st.subheader("Held-Out Test Metrics")
        st.dataframe(pd.read_csv(comp_path), width="stretch", hide_index=True)
    else:
        st.warning("Run notebooks/AcademiQ_Classification.ipynb to generate model_comparison.csv.")

    if cv_path.exists():
        st.subheader("5-Fold Stratified Cross-Validation Metrics")
        st.dataframe(pd.read_csv(cv_path), width="stretch", hide_index=True)

    if rep_path.exists():
        st.subheader("Per-Class Classification Reports")
        st.code(rep_path.read_text(encoding="utf-8"), language="text")

    st.divider()
    st.subheader("Regression Score Prediction Comparison")
    reg_comp_path = RESULTS_DIR / "regression_comparison.csv"
    reg_cv_path = RESULTS_DIR / "regression_cv_comparison.csv"
    reg_img_path = RESULTS_DIR / "actual_vs_predicted.png"

    if reg_comp_path.exists():
        st.dataframe(pd.read_csv(reg_comp_path), width="stretch", hide_index=True)
    if reg_cv_path.exists():
        st.subheader("Regression 5-Fold Cross-Validation Metrics")
        st.dataframe(pd.read_csv(reg_cv_path), width="stretch", hide_index=True)
    if reg_img_path.exists():
        st.image(str(reg_img_path), width="stretch")

# -----------------------------------------------------------------------------
# 4. Confusion Matrix
# -----------------------------------------------------------------------------
elif section == "Confusion Matrix":
    st.title("Confusion Matrix (Held-Out Test Set)")
    st.write("Actual vs. predicted class counts for all three models on the 1,322 test students.")

    cm_all = RESULTS_DIR / "confusion_matrices" / "confusion_matrices.png"
    cm_champ = RESULTS_DIR / "confusion_matrices" / "champion_confusion_matrix.png"

    if cm_all.exists():
        st.image(str(cm_all), width="stretch")
    else:
        st.warning("Confusion matrix plot not found.")

    if cm_champ.exists():
        st.subheader("Champion Model Confusion Matrix")
        st.image(str(cm_champ), width="stretch")

# -----------------------------------------------------------------------------
# 5. PCA Analysis
# -----------------------------------------------------------------------------
elif section == "PCA Analysis":
    st.title("PCA Dimensionality Reduction Analysis")
    st.write("PCA is fitted strictly on the standardized 40-column training matrix using a 95% cumulative explained variance threshold.")

    pca_comp_path = RESULTS_DIR / "pca_results" / "pca_comparison.csv"
    pca_var_path = RESULTS_DIR / "pca_results" / "pca_explained_variance.csv"
    pca_var_img = RESULTS_DIR / "pca_results" / "pca_explained_variance.png"
    pca_comp_img = RESULTS_DIR / "pca_results" / "pca_comparison.png"

    if pca_comp_path.exists():
        st.subheader("Classification Before vs. After PCA")
        st.dataframe(pd.read_csv(pca_comp_path), width="stretch", hide_index=True)

    if pca_comp_img.exists():
        st.image(str(pca_comp_img), width="stretch")

    if pca_var_img.exists():
        st.subheader("Cumulative Explained Variance")
        st.image(str(pca_var_img), width="stretch")

    if pca_var_path.exists():
        st.subheader("Explained Variance per Principal Component")
        st.dataframe(pd.read_csv(pca_var_path), width="stretch", hide_index=True)

# -----------------------------------------------------------------------------
# 6. Feature Ablation Results
# -----------------------------------------------------------------------------
elif section == "Feature Ablation Results":
    st.title("Feature Ablation Results")
    st.write("Measures how removing single features or feature groups affects Logistic Regression Accuracy and Macro F1-Score compared to the 19-feature baseline.")

    ab_path = RESULTS_DIR / "feature_ablation.csv"
    ab_img = RESULTS_DIR / "feature_ablation.png"

    if ab_path.exists():
        st.dataframe(pd.read_csv(ab_path), width="stretch", hide_index=True)
    else:
        st.warning("Feature ablation results not found.")

    if ab_img.exists():
        st.image(str(ab_img), width="stretch")

# -----------------------------------------------------------------------------
# 7. Testing & Validation
# -----------------------------------------------------------------------------
elif section == "Testing & Validation":
    st.title("Testing & Model Validation")
    st.write("Summarizes model validation (leakage checks, 5-fold cross-validation vs. held-out test) and executed project test reports.")

    reports_dir = PROJECT_ROOT / "reports"
    model_rep_path = reports_dir / "model_test_report.csv"
    model_cases_path = reports_dir / "model_test_cases.csv"
    sys_rep_path = reports_dir / "project_test_report.csv"

    tab_val, tab1, tab2, tab3 = st.tabs([
        "Model Validation",
        "50-Case Model Test Report",
        "Test Cases & Inputs (50 Cases)",
        "System & Pipeline Test Report (11 Cases)",
    ])

    with tab_val:
        st.subheader("1. Data Partitioning & Leakage Prevention")
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Total Dataset", "6,607")
        v2.metric("Training Set (80%)", "5,285")
        v3.metric("Held-Out Test (20%)", "1,322")
        v4.metric("Cross-Validation", "5-Fold")

        st.markdown(
            """
- **Target Leakage Guard:** `Exam_Score` is strictly excluded from all 19 input features.
- **Threshold Isolation:** Tier boundaries (`<= 66.0`, `66.0–69.0`, `> 69.0`) are computed strictly on training scores (`n = 5,285`).
- **Pipeline Isolation:** Imputation (`SimpleImputer`), scaling (`StandardScaler`), encoding (`OneHotEncoder`), and PCA are fitted strictly on training data.
"""
        )

        st.subheader("2. Generalisation Check: 5-Fold CV vs. Held-Out Test")
        clf_test_p = RESULTS_DIR / "model_comparison.csv"
        clf_cv_p = RESULTS_DIR / "model_cv_comparison.csv"
        if clf_test_p.exists() and clf_cv_p.exists():
            clf_val = pd.read_csv(clf_test_p)[["Model", "Accuracy", "F1-Score (Macro)"]].merge(
                pd.read_csv(clf_cv_p)[["Model", "CV Mean Accuracy", "CV Std Accuracy", "CV Mean F1-Score"]],
                on="Model",
            )
            st.write("**Classification Validation (5-Fold Stratified CV vs. Held-Out Test)**")
            st.dataframe(clf_val.round(4), width="stretch", hide_index=True)

        reg_test_p = RESULTS_DIR / "regression_comparison.csv"
        reg_cv_p = RESULTS_DIR / "regression_cv_comparison.csv"
        if reg_test_p.exists() and reg_cv_p.exists():
            reg_val = pd.read_csv(reg_test_p)[["Model", "MAE", "RMSE", "R2"]].merge(
                pd.read_csv(reg_cv_p)[["Model", "CV Mean MAE", "CV Mean RMSE", "CV Mean R2"]],
                on="Model",
            )
            st.write("**Regression Validation (5-Fold CV vs. Held-Out Test)**")
            st.dataframe(reg_val.round(4), width="stretch", hide_index=True)

        st.info(
            "Logistic Regression achieves 96.40% CV Accuracy vs. 96.90% Test Accuracy, "
            "confirming strong generalisation with no overfitting."
        )

        st.subheader("3. Input Schema & Bounds Validation")
        bounds_df = pd.DataFrame([
            {"Feature": k, "Min Allowed": v[0], "Max Allowed": v[1], "Default": v[2]}
            for k, v in NUMERICAL_BOUNDS.items()
        ])
        st.dataframe(bounds_df, width="stretch", hide_index=True)

    with tab1:
        if model_rep_path.exists():
            rep_df = pd.read_csv(model_rep_path)
            total_n = len(rep_df)
            passed_n = int((rep_df["Category_Match"] == "PASS").sum())
            failed_n = total_n - passed_n

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Test Cases", total_n)
            m2.metric("Passed", passed_n)
            m3.metric("Failed", failed_n)

            scenarios = ["All"] + sorted(rep_df["Scenario"].unique().tolist())
            selected_scen = st.selectbox("Filter by Scenario", scenarios)
            view_df = rep_df if selected_scen == "All" else rep_df[rep_df["Scenario"] == selected_scen]
            st.dataframe(view_df, width="stretch", hide_index=True)
        else:
            st.warning("Run `python tests/generate_model_test_report.py` to generate model_test_report.csv.")

    with tab2:
        if model_cases_path.exists():
            cases_df = pd.read_csv(model_cases_path)
            st.dataframe(cases_df, width="stretch", hide_index=True)
        else:
            st.warning("Run `python tests/generate_model_test_report.py` to generate model_test_cases.csv.")

    with tab3:
        if sys_rep_path.exists():
            sys_df = pd.read_csv(sys_rep_path)
            s_total = len(sys_df)
            s_pass = int((sys_df["Pass/Fail Status"] == "PASS").sum())
            st.metric("System Test Suite Pass Rate", f"{s_pass} / {s_total}")
            st.dataframe(sys_df, width="stretch", hide_index=True)
        else:
            st.warning("Run `python tests/test_academiq.py` to generate project_test_report.csv.")
