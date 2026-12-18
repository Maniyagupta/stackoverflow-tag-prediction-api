
"""Automated model retraining and quality evaluation."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import argparse
import json

import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from ChatGPT_retrain_ml import create_model


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

TRAINING_PATH = ROOT / "data" / "training_dataset.csv"

TEST_PATH = (
    ROOT / "data" / "evaluation" /
    "fixed_test.csv"
)

PRODUCTION_PATH = (
    ROOT / "models" /
    "ChatGPT_ML_TFIDF_LogisticRegression.joblib"
)

CANDIDATE_PATH = (
    ROOT / "models" / "candidates" /
    "ML_automated_candidate.joblib"
)

REPORT_DIR = ROOT / "reports" / "automation"

REPORT_PATH = REPORT_DIR / "retraining_report.json"

STATE_PATH = REPORT_DIR / "retraining_state.json"


# ==================================================
# 2. NORMALIZE QUESTION TITLES
# ==================================================

def title_key(series):

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )


# ==================================================
# 3. GENERATE DATA FINGERPRINT
# ==================================================


def dataset_hash(df):
    normalized = (
        df[["title", "tag_name"]]
        .sort_values(["title", "tag_name"])
        .reset_index(drop=True)
    )

    csv_content = normalized.to_csv(
        index=False,
        lineterminator="\n"
    )

    return hashlib.sha256(
        csv_content.encode("utf-8")
    ).hexdigest()


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==================================================
# 4. EVALUATE MODEL
# ==================================================

def evaluate_model(model, test_df):

    actual = test_df["tag_name"]

    predictions = model.predict(
        test_df["title"]
    )

    evaluation_labels = sorted(
        actual.unique().tolist()
    )

    metrics = {
        "accuracy": float(
            accuracy_score(actual, predictions)
        ),

        "macro_f1": float(
            f1_score(
                actual,
                predictions,
                labels=evaluation_labels,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                actual,
                predictions,
                labels=evaluation_labels,
                average="weighted",
                zero_division=0
            )
        ),

        "supported_labels": (
            model.named_steps["classifier"]
            .classes_.tolist()
        ),

        "classification_report": classification_report(
            actual,
            predictions,
            labels=evaluation_labels,
            output_dict=True,
            zero_division=0
        )
    }

    return metrics


# ==================================================
# 5. MODEL QUALITY GATE
# ==================================================

def quality_gate(baseline, candidate):

    checks = {
        "all_tags_preserved": (
            set(candidate["supported_labels"]) ==
            set(baseline["supported_labels"])
        ),

        "accuracy_not_decreased": (
            candidate["accuracy"] >=
            baseline["accuracy"]
        ),

        "macro_f1_not_decreased": (
            candidate["macro_f1"] >=
            baseline["macro_f1"]
        ),

        "weighted_f1_not_decreased": (
            candidate["weighted_f1"] >=
            baseline["weighted_f1"]
        ),

        "at_least_one_metric_improved": any(
            candidate[metric] > baseline[metric]
            for metric in [
                "accuracy",
                "macro_f1",
                "weighted_f1"
            ]
        )
    }

    passed = all(checks.values())

    return passed, checks


# ==================================================
# 6. SAVE JSON REPORTS
# ==================================================

def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

    temporary_path.replace(path)


# ==================================================
# 7. MAIN AUTOMATED RETRAINING PIPELINE
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain even if data has not changed"
    )

    args = parser.parse_args()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CANDIDATE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nAUTOMATED MODEL RETRAINING")
    print("=" * 60)

    # Load production model

    baseline_model = joblib.load(
        PRODUCTION_PATH
    )

    labels = (
        baseline_model.named_steps["classifier"]
        .classes_.tolist()
    )

    # Load protected training and evaluation datasets

    train_df = pd.read_csv(TRAINING_PATH)

    test_df = pd.read_csv(TEST_PATH)

    train_df = train_df.dropna(
        subset=["title", "tag_name"]
    ).copy()

    train_df = train_df[
        train_df["tag_name"].isin(labels)
    ].copy()

    if len(test_df) != 409:

        raise ValueError(
            "Protected evaluation dataset size changed."
        )

    if test_df[["title", "tag_name"]].isnull().any().any():

        raise ValueError(
            "Protected evaluation data contains missing values."
        )

    if not set(test_df["tag_name"]).issubset(labels):

        raise ValueError(
            "Unsupported evaluation tags detected."
        )

    # Check for data leakage

    overlap = (
        set(title_key(train_df["title"])) &
        set(title_key(test_df["title"]))
    )

    if overlap:

        raise ValueError(
            "Data leakage detected!"
        )

    print("Data leakage check: PASSED")

    print(
        "Eligible training questions:",
        len(train_df)
    )

    print(
        "Protected test questions:",
        len(test_df)
    )

    # Ensure all production classes remain available

    missing_labels = (
        set(labels) -
        set(train_df["tag_name"])
    )

    if missing_labels:

        raise ValueError(
            f"Missing training classes: {missing_labels}"
        )

    # Generate fingerprints

    current_hash = dataset_hash(train_df)

    evaluation_hash = dataset_hash(test_df)

    production_hash = file_hash(PRODUCTION_PATH)

    script_hash = file_hash(Path(__file__))

    trainer_hash = file_hash(
        ROOT / "src" / "ChatGPT_retrain_ml.py"
    )

    previous_state = {}

    if STATE_PATH.exists():

        previous_state = json.loads(
            STATE_PATH.read_text(
                encoding="utf-8"
            )
        )

    # Verify evaluation dataset integrity

    previous_evaluation_hash = previous_state.get(
        "evaluation_hash"
    )

    if (
        previous_evaluation_hash
        and previous_evaluation_hash != evaluation_hash
    ):

        raise ValueError(
            "Protected evaluation dataset has been modified."
        )

    # Check whether retraining is necessary

    unchanged = (
        previous_state.get("training_hash") == current_hash
        and previous_state.get("production_hash") == production_hash
        and previous_state.get("script_hash") == script_hash
        and previous_state.get("trainer_hash") == trainer_hash
        and CANDIDATE_PATH.exists()
        and REPORT_PATH.exists()
    )

    if unchanged and not args.force:

        print("\nTraining data and configuration unchanged.")
        print("Retraining skipped.")

        return

    print("\nRetraining required.")

    # Evaluate existing production model

    print("\nEvaluating production model...")

    baseline_metrics = evaluate_model(
        baseline_model,
        test_df
    )

    # Train candidate model

    print("Training new candidate model...")

    candidate_model = create_model()

    candidate_model.fit(
        train_df["title"],
        train_df["tag_name"]
    )

    # Evaluate candidate model

    print("Evaluating candidate model...")

    candidate_metrics = evaluate_model(
        candidate_model,
        test_df
    )

    # Compare model performance

    passed, checks = quality_gate(
        baseline_metrics,
        candidate_metrics
    )

    comparison = pd.DataFrame([
        {
            "Model": "Production",
            "Accuracy (%)": round(
                baseline_metrics["accuracy"] * 100, 2
            ),
            "Macro F1 (%)": round(
                baseline_metrics["macro_f1"] * 100, 2
            ),
            "Weighted F1 (%)": round(
                baseline_metrics["weighted_f1"] * 100, 2
            )
        },
        {
            "Model": "Candidate",
            "Accuracy (%)": round(
                candidate_metrics["accuracy"] * 100, 2
            ),
            "Macro F1 (%)": round(
                candidate_metrics["macro_f1"] * 100, 2
            ),
            "Weighted F1 (%)": round(
                candidate_metrics["weighted_f1"] * 100, 2
            )
        }
    ])

    print("\nMODEL PERFORMANCE COMPARISON")
    print("=" * 70)

    print(
        comparison.to_string(index=False)
    )

    # Save candidate separately

    temporary_model = CANDIDATE_PATH.with_suffix(".tmp")

    joblib.dump(
        candidate_model,
        temporary_model
    )

    temporary_model.replace(CANDIDATE_PATH)

    # Print quality gate results

    print("\nMODEL QUALITY CHECKS")
    print("=" * 60)

    for name, result in checks.items():

        status = "PASSED" if result else "FAILED"

        print(f"{name}: {status}")

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    # Save evaluation report

    report = {
        "timestamp": timestamp,

        "training_questions": int(len(train_df)),

        "test_questions": int(len(test_df)),

        "training_hash": current_hash,

        "evaluation_hash": evaluation_hash,

        "production_hash": production_hash,

        "candidate_hash": file_hash(CANDIDATE_PATH),

        "baseline_metrics": baseline_metrics,

        "candidate_metrics": candidate_metrics,

        "quality_checks": checks,

        "quality_gate_passed": passed,

        "fresh_validation_required": True,

        "deployment_approved": False
    }

    save_json(report, REPORT_PATH)

    # Save state for future scheduled runs

    state = {
        "last_retraining": timestamp,

        "training_hash": current_hash,

        "evaluation_hash": evaluation_hash,

        "production_hash": production_hash,

        "script_hash": script_hash,

        "trainer_hash": trainer_hash,

        "quality_gate_passed": passed
    }

    save_json(state, STATE_PATH)

    print("\nFINAL DECISION")
    print("=" * 60)

    if passed:

        print("Quality gate: PASSED")
        print("Candidate eligible for further validation.")

    else:

        print("Quality gate: FAILED")
        print("Retain existing production model.")

    print("Automatic deployment: NOT APPROVED")
    print("Fresh validation is required.")

    print("\nCandidate saved:", CANDIDATE_PATH)

    print("Report saved:", REPORT_PATH)

    print("Retraining state saved:", STATE_PATH)

    print("Production model remains unchanged.")


if __name__ == "__main__":
    main()
