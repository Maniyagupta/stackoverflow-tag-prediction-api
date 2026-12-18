
"""Retrain and evaluate Stack Overflow tag prediction models."""

from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "combined_dataset.csv"

BASELINE_PATH = (
    ROOT / "models" /
    "ChatGPT_ML_TFIDF_LogisticRegression.joblib"
)

MODEL_DIR = ROOT / "models" / "candidates"
REPORT_DIR = ROOT / "reports" / "retraining"

RANDOM_STATE = 42


# ==================================================
# 2. CREATE A FRESH ML MODEL
# ==================================================

def create_model():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=150000,
                strip_accents="unicode",
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                solver="lbfgs",
                C=4.0
            )
        )
    ])


# ==================================================
# 3. EVALUATE A MODEL
# ==================================================

def evaluate_model(name, model, test_df, labels):

    y_true = test_df["tag_name"]
    predictions = model.predict(test_df["title"])

    # Calculate macro F1 on classes present in the test set
    evaluation_labels = sorted(y_true.unique().tolist())

    # Keep all supported classes in the confusion matrix
    # so incorrect predictions are not hidden.
    matrix_labels = sorted(
        set(labels) | set(predictions)
    )

    metrics = {
        "model": name,

        "n_test": int(len(test_df)),

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=evaluation_labels,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=evaluation_labels,
                average="weighted",
                zero_division=0
            )
        ),

        "classification_report": classification_report(
            y_true,
            predictions,
            labels=evaluation_labels,
            output_dict=True,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=matrix_labels
        ).tolist(),

        "evaluation_labels": evaluation_labels,

        "confusion_matrix_labels": matrix_labels,

        "supported_labels": (
            model.named_steps["classifier"]
            .classes_.tolist()
        )
    }

    print(f"\n{name}")
    print("-" * 40)

    print(
        f"Accuracy:    "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro F1:    "
        f"{metrics['macro_f1'] * 100:.2f}%"
    )

    print(
        f"Weighted F1: "
        f"{metrics['weighted_f1'] * 100:.2f}%"
    )

    return metrics


# ==================================================
# 4. MAIN RETRAINING PIPELINE
# ==================================================

def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing production model

    baseline = joblib.load(BASELINE_PATH)

    labels = (
        baseline.named_steps["classifier"]
        .classes_.tolist()
    )

    # Load combined dataset

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(
        subset=["title", "tag_name", "source"]
    ).copy()

    # Keep original supported classes

    df = df[
        df["tag_name"].isin(labels)
    ].copy()

    old_df = df[
        df["source"] == "old"
    ].copy()

    new_df = df[
        df["source"] == "new"
    ].copy()

    print("Supported classes:", len(labels))
    print("Eligible old questions:", len(old_df))
    print("Eligible new questions:", len(new_df))

    # ==================================================
    # 5. HANDLE MISSING AND RARE CLASSES
    # ==================================================

    counts = new_df["tag_name"].value_counts()

    counts = counts.reindex(
        labels,
        fill_value=0
    )

    print("\nNew dataset class distribution:")
    print(counts)

    excluded_labels = (
        counts[counts < 2].index.tolist()
    )

    evaluation_labels = (
        counts[counts >= 2].index.tolist()
    )

    print("\nExcluded classes:", excluded_labels)
    print("Evaluation classes:", evaluation_labels)

    # Retain rare new examples for combined training only

    rare_new_df = new_df[
        new_df["tag_name"].isin(excluded_labels)
    ].copy()

    # Keep eligible classes for the common evaluation

    new_df = new_df[
        new_df["tag_name"].isin(evaluation_labels)
    ].copy()

    print(
        "Eligible evaluation questions:",
        len(new_df)
    )

    if len(evaluation_labels) < 2:
        raise ValueError(
            "Not enough eligible classes for training."
        )

    # ==================================================
    # 6. CREATE TRAINING AND TEST DATASETS
    # ==================================================

    # Split each class separately so that every eligible
    # class has at least one training and one test example.

    train_parts = []
    test_parts = []

    for label in evaluation_labels:

        class_df = new_df[
            new_df["tag_name"] == label
        ].copy()

        class_train, class_test = train_test_split(
            class_df,
            test_size=0.2,
            random_state=RANDOM_STATE
        )

        train_parts.append(class_train)
        test_parts.append(class_test)

    new_train = pd.concat(
        train_parts,
        ignore_index=True
    ).sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    test_df = pd.concat(
        test_parts,
        ignore_index=True
    ).reset_index(drop=True)

    # Combine historical and new training questions

    combined_train = pd.concat(
        [old_df, new_train, rare_new_df],
        ignore_index=True
    )

    print("\nTraining and testing sizes:")

    print(
        "V2 training questions:",
        len(new_train)
    )

    print(
        "V3 training questions:",
        len(combined_train)
    )

    print(
        "Common test questions:",
        len(test_df)
    )

    print("\nTest dataset class distribution:")

    print(
        test_df["tag_name"].value_counts()
    )

    # Save the held-out test dataset

    test_df.to_csv(
        REPORT_DIR / "held_out_test.csv",
        index=False
    )

    # ==================================================
    # 7. EVALUATE V1 - EXISTING BASELINE
    # ==================================================

    baseline_metrics = evaluate_model(
        "V1 - Existing baseline",
        baseline,
        test_df,
        labels
    )

    # ==================================================
    # 8. TRAIN V2 - NEW DATA ONLY
    # ==================================================

    print("\nTraining V2...")

    new_model = create_model()

    new_model.fit(
        new_train["title"],
        new_train["tag_name"]
    )

    new_metrics = evaluate_model(
        "V2 - New data only",
        new_model,
        test_df,
        labels
    )

    # ==================================================
    # 9. TRAIN V3 - COMBINED DATA
    # ==================================================

    print("\nTraining V3...")

    combined_model = create_model()

    combined_model.fit(
        combined_train["title"],
        combined_train["tag_name"]
    )

    combined_metrics = evaluate_model(
        "V3 - Combined data",
        combined_model,
        test_df,
        labels
    )

    # ==================================================
    # 10. SAVE CANDIDATE MODELS
    # ==================================================

    joblib.dump(
        new_model,
        MODEL_DIR / "ML_V2_new_data.joblib"
    )

    joblib.dump(
        combined_model,
        MODEL_DIR / "ML_V3_combined_data.joblib"
    )

    # ==================================================
    # 11. SAVE EVALUATION REPORTS
    # ==================================================

    all_metrics = [
        baseline_metrics,
        new_metrics,
        combined_metrics
    ]

    report = {
        "random_state": RANDOM_STATE,

        "original_labels": labels,

        "evaluation_labels": evaluation_labels,

        "excluded_labels": excluded_labels,

        "v2_training_questions": int(len(new_train)),

        "v3_training_questions": int(
            len(combined_train)
        ),

        "test_questions": int(len(test_df)),

        "results": all_metrics
    }

    report_path = REPORT_DIR / "ML_comparison.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    # ==================================================
    # 12. CREATE COMPARISON TABLE
    # ==================================================

    comparison = pd.DataFrame([
        {
            "Model": m["model"],

            "Accuracy (%)": round(
                m["accuracy"] * 100, 2
            ),

            "Macro F1 (%)": round(
                m["macro_f1"] * 100, 2
            ),

            "Weighted F1 (%)": round(
                m["weighted_f1"] * 100, 2
            ),

            "Supported Tags": len(
                m["supported_labels"]
            )
        }

        for m in all_metrics
    ])

    comparison.to_csv(
        REPORT_DIR / "ML_comparison.csv",
        index=False
    )

    print("\nFINAL MODEL COMPARISON")
    print("=" * 90)

    print(
        comparison.to_string(index=False)
    )

    print("\nCandidate models saved:", MODEL_DIR)
    print("Evaluation reports saved:", REPORT_DIR)

    print(
        "\nExisting deployed model remains unchanged."
    )


if __name__ == "__main__":
    main()
