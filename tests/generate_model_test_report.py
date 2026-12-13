"""
Generate 50 multi-scenario test cases and model evaluation report:
1. reports/model_test_cases.csv   -> All 19 inputs + Scenario + Required Outputs (50 cases)
2. reports/model_test_report.csv  -> Test Case + Expected Output + Actual Model Output + Status
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import FEATURE_COLUMNS, NUMERICAL_BOUNDS, validate_student_input

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    raw = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "Student Performance Factors.csv")
    raw.loc[raw["Exam_Score"] > 100, "Exam_Score"] = 100
    X = raw.drop(columns=["Exam_Score"])
    y_score = raw["Exam_Score"]
    _, X_te_raw, _, y_te_score = train_test_split(X, y_score, test_size=0.20, random_state=42)

    te_cleaned = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test_cleaned.csv")
    te_df = te_cleaned.copy()
    te_df["Actual_Exam_Score"] = y_te_score.values
    te_df["Had_Raw_Missing"] = X_te_raw.isnull().any(axis=1).values

    clf = joblib.load(PROJECT_ROOT / "models" / "saved_models" / "logistic_regression.pkl")
    reg = joblib.load(PROJECT_ROOT / "models" / "saved_models" / "multiple_linear_regression.pkl")

    cases_rows = []
    report_rows = []
    used_indices = set()

    def add_heldout_case(tc_num, scenario, idx):
        used_indices.add(idx)
        tc_id = f"MTC-{tc_num:02d}"
        row = te_df.loc[idx]
        x_in = te_cleaned.loc[[idx], FEATURE_COLUMNS]
        exp_cat = str(row["Performance_Category"])
        exp_score = float(row["Actual_Exam_Score"])

        pred_cat = str(clf.predict(x_in)[0])
        conf = float(np.max(clf.predict_proba(x_in)[0]))
        pred_score = float(reg.predict(x_in)[0])

        case_entry = {"Test_Case_ID": tc_id, "Scenario": scenario, "Source": f"Held-out Test Row #{idx}"}
        for col in FEATURE_COLUMNS:
            case_entry[col] = row[col]
        case_entry["Required_Output_Category"] = exp_cat
        case_entry["Required_Output_Score"] = exp_score
        cases_rows.append(case_entry)

        report_rows.append({
            "Test_Case_ID": tc_id,
            "Scenario": scenario,
            "Input_Summary": (
                f"Hours={row['Hours_Studied']}, Att={row['Attendance']}%, "
                f"Prev={row['Previous_Scores']}, Tut={row['Tutoring_Sessions']}, "
                f"Res={row['Access_to_Resources']}, ParInv={row['Parental_Involvement']}"
            ),
            "Expected_Output": f"{exp_cat} ({exp_score:.1f})",
            "Model_Output": f"{pred_cat} ({pred_score:.2f}, conf={conf:.2f})",
            "Category_Match": "PASS" if pred_cat == exp_cat else "FAIL",
            "Abs_Score_Error": round(abs(exp_score - pred_score), 2),
        })

    tc_counter = 1

    # 1. 12 Developing + 12 Proficient + 12 Advanced held-out test cases (36 cases)
    for cat in ["Developing", "Proficient", "Advanced"]:
        sub = te_df[te_df["Performance_Category"] == cat]
        picks = np.linspace(0, len(sub) - 1, 12, dtype=int)
        for idx in sub.iloc[picks].index:
            add_heldout_case(tc_counter, f"Held-Out {cat}", int(idx))
            tc_counter += 1

    # 2. 3 Held-out cases with missing values in raw data (imputation scenario)
    missing_sub = te_df[(te_df["Had_Raw_Missing"]) & (~te_df.index.isin(used_indices))]
    for idx in missing_sub.head(3).index:
        add_heldout_case(tc_counter, "Raw Missing Value Imputed", int(idx))
        tc_counter += 1

    # 3. 3 Held-out extreme / outlier high-score cases (Exam_Score >= 85)
    high_sub = te_df[(te_df["Actual_Exam_Score"] >= 85) & (~te_df.index.isin(used_indices))]
    for idx in high_sub.head(3).index:
        add_heldout_case(tc_counter, "Extreme High-Score Student", int(idx))
        tc_counter += 1

    # Baseline template for synthetic boundary/invalid scenarios
    base_profile = {col: te_cleaned.iloc[0][col] for col in FEATURE_COLUMNS}
    for col in NUMERICAL_BOUNDS:
        base_profile[col] = int(base_profile[col])

    # 4. 2 Boundary cases (min bounds & max bounds -> 44)
    min_profile = {**base_profile, **{k: v[0] for k, v in NUMERICAL_BOUNDS.items()}}
    max_profile = {**base_profile, **{k: v[1] for k, v in NUMERICAL_BOUNDS.items()}}
    for scenario, prof, exp_cat in [
        ("Boundary Minimum Inputs", min_profile, "Developing"),
        ("Boundary Maximum Inputs", max_profile, "Advanced"),
    ]:
        tc_id = f"MTC-{tc_counter:02d}"
        tc_counter += 1
        ok, _ = validate_student_input(prof)
        x_in = pd.DataFrame([prof], columns=FEATURE_COLUMNS)
        pred_cat = str(clf.predict(x_in)[0])
        pred_score = float(reg.predict(x_in)[0])
        conf = float(np.max(clf.predict_proba(x_in)[0]))

        cases_rows.append({
            "Test_Case_ID": tc_id, "Scenario": scenario, "Source": "Synthetic Boundary",
            **prof, "Required_Output_Category": exp_cat, "Required_Output_Score": "Valid in [0, 100]",
        })
        report_rows.append({
            "Test_Case_ID": tc_id,
            "Scenario": scenario,
            "Input_Summary": f"Hours={prof['Hours_Studied']}, Att={prof['Attendance']}%, Prev={prof['Previous_Scores']}, Tut={prof['Tutoring_Sessions']}",
            "Expected_Output": f"{exp_cat} (valid score)",
            "Model_Output": f"{pred_cat} ({pred_score:.2f}, conf={conf:.2f})",
            "Category_Match": "PASS" if (ok and pred_cat == exp_cat) else "FAIL",
            "Abs_Score_Error": "N/A",
        })

    # 5. 6 Invalid / Missing Input Validation cases (45..50)
    invalid_scenarios = [
        ("Invalid Out-of-Range (Attendance > 100)", {**base_profile, "Attendance": 150}, "Validation Error"),
        ("Invalid Negative Input (Hours_Studied < 1)", {**base_profile, "Hours_Studied": -5}, "Validation Error"),
        ("Invalid Out-of-Range (Sleep_Hours > 10)", {**base_profile, "Sleep_Hours": 18}, "Validation Error"),
        ("Invalid Categorical Option (Gender='Other')", {**base_profile, "Gender": "Other"}, "Validation Error"),
        ("Missing Required Value (Attendance=None)", {**base_profile, "Attendance": None}, "Validation Error"),
        ("Missing Feature Key (Hours_Studied omitted)", {k: v for k, v in base_profile.items() if k != "Hours_Studied"}, "Validation Error"),
    ]

    for scenario, bad_prof, exp_out in invalid_scenarios:
        tc_id = f"MTC-{tc_counter:02d}"
        tc_counter += 1
        ok, msg = validate_student_input(bad_prof)

        case_entry = {"Test_Case_ID": tc_id, "Scenario": scenario, "Source": "Validation Check"}
        for col in FEATURE_COLUMNS:
            case_entry[col] = bad_prof.get(col, "<MISSING>")
        case_entry["Required_Output_Category"] = exp_out
        case_entry["Required_Output_Score"] = exp_out
        cases_rows.append(case_entry)

        report_rows.append({
            "Test_Case_ID": tc_id,
            "Scenario": scenario,
            "Input_Summary": scenario,
            "Expected_Output": "Rejected by validate_student_input()",
            "Model_Output": f"Rejected: {msg}" if not ok else "Accepted (unexpected)",
            "Category_Match": "PASS" if not ok else "FAIL",
            "Abs_Score_Error": "N/A",
        })

    cases_path = REPORTS_DIR / "model_test_cases.csv"
    report_path = REPORTS_DIR / "model_test_report.csv"
    pd.DataFrame(cases_rows).to_csv(cases_path, index=False)
    pd.DataFrame(report_rows).to_csv(report_path, index=False)

    df_rep = pd.DataFrame(report_rows)
    print(f"Total test cases generated: {len(df_rep)}")
    print("Status counts:", df_rep["Category_Match"].value_counts().to_dict())
    print("Scenario breakdown:")
    print(df_rep.groupby(["Scenario", "Category_Match"]).size().to_string())


if __name__ == "__main__":
    main()
