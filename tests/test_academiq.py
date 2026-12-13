"""
AcademiQ Project Test Suite & Test Report Generator
Run directly: python tests/test_academiq.py
Or with pytest: pytest tests/test_academiq.py
"""

import csv
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import CATEGORICAL_OPTIONS, FEATURE_COLUMNS, NUMERICAL_BOUNDS, validate_student_input

VALID_CLASSES = {"Developing", "Proficient", "Advanced"}

SAMPLE_STUDENT = {
    "Hours_Studied": 20,
    "Attendance": 80,
    "Parental_Involvement": "Medium",
    "Access_to_Resources": "Medium",
    "Extracurricular_Activities": "Yes",
    "Sleep_Hours": 7,
    "Previous_Scores": 75,
    "Motivation_Level": "Medium",
    "Internet_Access": "Yes",
    "Tutoring_Sessions": 1,
    "Family_Income": "Medium",
    "Teacher_Quality": "Medium",
    "School_Type": "Public",
    "Peer_Influence": "Neutral",
    "Physical_Activity": 3,
    "Learning_Disabilities": "No",
    "Parental_Education_Level": "College",
    "Distance_from_Home": "Near",
    "Gender": "Female",
}


def run_all_tests() -> list[dict]:
    results = []

    def record(tc_id, category, desc, inp, expected, fn):
        try:
            actual = fn()
            status = "PASS"
        except Exception as exc:
            actual = f"ERROR: {exc}"
            status = "FAIL"
        results.append({
            "Test Case ID": tc_id,
            "Category": category,
            "Test Description": desc,
            "Input": inp,
            "Expected Output": expected,
            "Actual Output": actual,
            "Pass/Fail Status": status,
        })

    # TC-01: Dataset loading
    def tc01():
        df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "Student Performance Factors.csv")
        assert df.shape == (6607, 20), f"Unexpected shape {df.shape}"
        assert "Exam_Score" in df.columns
        return f"Loaded shape={df.shape}, 20 columns verified"

    record(
        "TC-01",
        "Dataset Loading",
        "Dataset loading and schema verification",
        "data/raw/Student Performance Factors.csv",
        "Shape (6607, 20) with Exam_Score and 19 predictors",
        tc01,
    )

    # TC-02: Missing-value handling
    def tc02():
        raw_df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "Student Performance Factors.csv")
        raw_missing = int(raw_df.isnull().sum().sum())
        prep = joblib.load(PROJECT_ROOT / "models" / "saved_models" / "preprocessor.pkl")
        Xt = prep.transform(raw_df.drop(columns=["Exam_Score"]))
        out_missing = int(np.isnan(Xt).sum())
        assert raw_missing == 235
        assert out_missing == 0
        return f"Raw missing={raw_missing}; transformed missing={out_missing}"

    record(
        "TC-02",
        "Missing Values",
        "Missing-value detection and training-fitted imputation",
        "Raw dataset (235 missing cells) -> saved preprocessor.pkl",
        "0 NaN values after preprocessing",
        tc02,
    )

    # TC-03: Duplicate handling
    def tc03():
        raw_df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "Student Performance Factors.csv")
        orig_dups = int(raw_df.duplicated().sum())
        with_dup = pd.concat([raw_df, raw_df.iloc[[0]]], ignore_index=True)
        deduped = with_dup.drop_duplicates()
        assert orig_dups == 0
        assert len(deduped) == len(raw_df)
        return f"Original duplicates={orig_dups}; synthetic duplicate removed ({len(with_dup)} -> {len(deduped)})"

    record(
        "TC-03",
        "Duplicate Handling",
        "Duplicate record detection and removal",
        "Raw dataset + 1 injected duplicate row",
        "0 duplicates in raw data; injected duplicate removed",
        tc03,
    )

    # TC-04: Data preprocessing & leakage check
    def tc04():
        tr_c = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "train_cleaned.csv")
        te_c = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test_cleaned.csv")
        tr_p = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "train_preprocessed.csv")
        te_p = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test_preprocessed.csv")
        assert tr_c.shape == (5285, 20) and te_c.shape == (1322, 20)
        assert "Exam_Score" not in tr_c.columns and "Exam_Score" not in te_c.columns
        assert tr_p.isnull().sum().sum() == 0 and te_p.isnull().sum().sum() == 0
        return f"Train={tr_c.shape}, Test={te_c.shape}, Encoded={tr_p.shape[1]-1} features, Exam_Score excluded"

    record(
        "TC-04",
        "Preprocessing & Leakage",
        "Data preprocessing split integrity and zero Exam_Score leakage",
        "data/processed/train_*.csv and test_*.csv",
        "5285 train / 1322 test rows, 0 NaNs, Exam_Score excluded",
        tc04,
    )

    # TC-05: Model training artifacts check
    def tc05():
        expected_models = [
            "logistic_regression.pkl",
            "decision_tree.pkl",
            "random_forest.pkl",
            "pca_logistic_regression.pkl",
            "simple_linear_regression.pkl",
            "multiple_linear_regression.pkl",
        ]
        loaded = []
        for fname in expected_models:
            p = PROJECT_ROOT / "models" / "saved_models" / fname
            assert p.exists(), f"Missing {p}"
            _ = joblib.load(p)
            loaded.append(fname)
        return f"All {len(loaded)} saved models loaded: {', '.join(loaded)}"

    record(
        "TC-05",
        "Model Artifacts",
        "Trained classification and regression model artifacts verification",
        "models/saved_models/*.pkl",
        "All 6 trained pipelines exist and load cleanly",
        tc05,
    )

    # TC-06: Model prediction & probability validation
    def tc06():
        model = joblib.load(PROJECT_ROOT / "models" / "saved_models" / "logistic_regression.pkl")
        df_in = pd.DataFrame([SAMPLE_STUDENT], columns=FEATURE_COLUMNS)
        pred = str(model.predict(df_in)[0])
        probs = model.predict_proba(df_in)[0]
        assert pred in VALID_CLASSES
        assert np.isclose(probs.sum(), 1.0, atol=1e-6)
        return f"Predicted={pred}, Probabilities sum={probs.sum():.6f}"

    record(
        "TC-06",
        "Classification Prediction",
        "Single-student prediction and class probability validation",
        "Median baseline student profile (19 features)",
        "Valid class in {Developing, Proficient, Advanced} & sum(probs)=1.0",
        tc06,
    )

    # TC-07: Held-out test evaluation & confusion matrix validation
    def tc07():
        te_c = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test_cleaned.csv")
        X_te = te_c.drop(columns=["Performance_Category"])
        y_te = te_c["Performance_Category"]
        model = joblib.load(PROJECT_ROOT / "models" / "saved_models" / "logistic_regression.pkl")
        y_pred = model.predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        f1 = f1_score(y_te, y_pred, average="macro")
        cm = confusion_matrix(y_te, y_pred, labels=["Developing", "Proficient", "Advanced"])
        assert cm.shape == (3, 3) and cm.sum() == 1322
        assert acc > 0.90 and f1 > 0.90
        return f"Test Acc={acc:.4f}, Macro F1={f1:.4f}, CM shape={cm.shape}, sum={cm.sum()}"

    record(
        "TC-07",
        "Classification Evaluation",
        "Held-out test classification metrics and 3x3 confusion matrix check",
        "test_cleaned.csv (n=1322) -> logistic_regression.pkl",
        "3x3 Confusion Matrix summing to 1322; Acc > 0.90; Macro F1 > 0.90",
        tc07,
    )

    # TC-08: Invalid and missing user inputs
    def tc08():
        bad_missing = {k: v for k, v in SAMPLE_STUDENT.items() if k != "Attendance"}
        ok1, msg1 = validate_student_input(bad_missing)
        bad_range = {**SAMPLE_STUDENT, "Attendance": 150}
        ok2, msg2 = validate_student_input(bad_range)
        bad_cat = {**SAMPLE_STUDENT, "Gender": "Other"}
        ok3, msg3 = validate_student_input(bad_cat)
        assert not ok1 and not ok2 and not ok3
        # Also verify pipeline handles unseen category gracefully if bypassed
        model = joblib.load(PROJECT_ROOT / "models" / "saved_models" / "logistic_regression.pkl")
        pred_unseen = str(model.predict(pd.DataFrame([bad_cat], columns=FEATURE_COLUMNS))[0])
        assert pred_unseen in VALID_CLASSES
        return f"Validation rejected missing/out-of-range/invalid category; encoder handled unknown gracefully ({pred_unseen})"

    record(
        "TC-08",
        "Invalid Inputs",
        "Invalid, out-of-bounds, and missing user input handling",
        "Missing Attendance; Attendance=150; Gender='Other'",
        "Validation rejects all 3 invalid inputs; pipeline does not crash",
        tc08,
    )

    # TC-09: Boundary input values
    def tc09():
        model = joblib.load(PROJECT_ROOT / "models" / "saved_models" / "logistic_regression.pkl")
        min_profile = {**SAMPLE_STUDENT, **{k: v[0] for k, v in NUMERICAL_BOUNDS.items()}}
        max_profile = {**SAMPLE_STUDENT, **{k: v[1] for k, v in NUMERICAL_BOUNDS.items()}}
        ok_min, _ = validate_student_input(min_profile)
        ok_max, _ = validate_student_input(max_profile)
        assert ok_min and ok_max
        p_min = str(model.predict(pd.DataFrame([min_profile], columns=FEATURE_COLUMNS))[0])
        p_max = str(model.predict(pd.DataFrame([max_profile], columns=FEATURE_COLUMNS))[0])
        assert p_min in VALID_CLASSES and p_max in VALID_CLASSES
        return f"Min bounds -> {p_min}; Max bounds -> {p_max}"

    record(
        "TC-09",
        "Boundary Values",
        "Boundary numerical input values (min and max bounds)",
        "All numerical features at min bounds vs max bounds",
        "Both pass validation and return valid class predictions",
        tc09,
    )

    # TC-10: Streamlit application functionality across all 6 sections
    def tc10():
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
        at.run()
        assert not at.exception, f"Home error: {at.exception}"

        sections = [
            "Student Performance Prediction",
            "Model Performance Comparison",
            "Confusion Matrix",
            "PCA Analysis",
            "Feature Ablation Results",
            "Test Report & Test Cases",
        ]
        for sec in sections:
            at.sidebar.radio[0].set_value(sec).run()
            assert not at.exception, f"Error on {sec}: {at.exception}"
            if sec == "Student Performance Prediction":
                at.button[0].click().run()
                assert not at.exception, f"Error on form submit: {at.exception}"
                assert len(at.success) > 0, "No prediction success banner displayed"
                assert "Predicted Score:" in at.success[0].value, "Missing regression score in prediction output"
        return "All 6 Streamlit sections rendered & both category + score predicted with 0 exceptions"

    record(
        "TC-10",
        "Streamlit Application",
        "Streamlit application navigation and dual prediction form execution",
        "app.py via streamlit.testing.v1.AppTest (all 6 sections + submit)",
        "0 exceptions; both category and regression score displayed",
        tc10,
    )

    # TC-11: Regression prediction and held-out test metrics
    def tc11():
        reg_model = joblib.load(PROJECT_ROOT / "models" / "saved_models" / "multiple_linear_regression.pkl")
        df_in = pd.DataFrame([SAMPLE_STUDENT], columns=FEATURE_COLUMNS)
        pred_score = float(reg_model.predict(df_in)[0])
        assert 40.0 <= pred_score <= 100.0, f"Unexpected predicted score {pred_score}"
        reg_csv = pd.read_csv(PROJECT_ROOT / "results" / "regression_comparison.csv")
        mlr_row = reg_csv[reg_csv["Model"] == "Multiple Linear Regression"].iloc[0]
        assert mlr_row["R2"] > 0.70 and mlr_row["MAE"] < 0.60
        return f"Sample score={pred_score:.2f}; Test MAE={mlr_row['MAE']:.4f}, RMSE={mlr_row['RMSE']:.4f}, R2={mlr_row['R2']:.4f}"

    record(
        "TC-11",
        "Regression Prediction & Evaluation",
        "Regression score prediction and held-out test metrics check",
        "Sample profile + results/regression_comparison.csv",
        "Valid score in [40, 100]; MLR Test R2 > 0.70 and MAE < 0.60",
        tc11,
    )

    return results


def write_reports(rows: list[dict]):
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Separate file of test cases used
    cases_path = reports_dir / "test_cases_used.csv"
    case_fields = ["Test Case ID", "Category", "Test Description", "Input", "Expected Output"]
    with open(cases_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=case_fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in case_fields})

    # 2. Project test execution report
    report_path = reports_dir / "project_test_report.csv"
    report_fields = ["Test Case ID", "Test Description", "Input", "Expected Output", "Actual Output", "Pass/Fail Status"]
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=report_fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in report_fields})

    return cases_path, report_path


def test_suite():
    rows = run_all_tests()
    write_reports(rows)
    failed = [r for r in rows if r["Pass/Fail Status"] != "PASS"]
    assert not failed, f"Failed test cases: {failed}"


if __name__ == "__main__":
    rows = run_all_tests()
    cases_path, report_path = write_reports(rows)
    for r in rows:
        print(f"[{r['Pass/Fail Status']}] {r['Test Case ID']}: {r['Actual Output']}")
    print(f"\nSaved test cases file: {cases_path}")
    print(f"Saved test report:     {report_path}")
