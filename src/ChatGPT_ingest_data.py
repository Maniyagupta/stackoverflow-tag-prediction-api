
"""Automated data ingestion for Stack Overflow tag prediction."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

INCOMING_DIR = DATA_DIR / "incoming"
PROCESSED_DIR = DATA_DIR / "processed"
EVALUATION_DIR = DATA_DIR / "evaluation"

COMBINED_PATH = DATA_DIR / "combined_dataset.csv"
TRAINING_PATH = DATA_DIR / "training_dataset.csv"
FIXED_TEST_PATH = EVALUATION_DIR / "fixed_test.csv"

EXPECTED_EVALUATION_HASH = (
    "df9b947ce344f8707a11fbb8b9abf287e65a4a8bb28e44f4263208c69caf6ab9"
)

CONFLICT_PATH = DATA_DIR / "conflicting_questions.csv"

REPORT_PATH = (
    ROOT / "reports" / "retraining" /
    "data_ingestion_report.json"
)

COLUMNS = ["title", "tag_name", "source"]


# ==================================================
# 2. CLEAN AND STANDARDIZE DATA
# ==================================================

def clean_data(df):

    df = df.dropna(
        subset=["title", "tag_name"]
    ).copy()

    df["title"] = (
        df["title"].astype(str).str.strip()
    )

    df["tag_name"] = (
        df["tag_name"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df = df[
        (df["title"] != "") &
        (df["tag_name"] != "")
    ].copy()

    df["title_key"] = (
        df["title"]
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )

    return df


# ==================================================
# 3. LOAD INCOMING CSV FILE
# ==================================================

def load_incoming_file(file_path):

    df = pd.read_csv(
        file_path,
        sep=None,
        engine="python",
        encoding="utf-8-sig"
    )

    df.columns = (
        df.columns.str.strip().str.lower()
    )

    original_rows = len(df)

    # New dataset format

    if {"question", "tag1"}.issubset(df.columns):

        df = df.rename(
            columns={
                "question": "title",
                "tag1": "tag_name"
            }
        )

    # Original Stack Overflow dataset format

    elif {
        "post_id",
        "title",
        "tag_name",
        "tag_position"
    }.issubset(df.columns):

        df["tag_position"] = pd.to_numeric(
            df["tag_position"],
            errors="coerce"
        )

        df = df.dropna(
            subset=[
                "post_id",
                "title",
                "tag_name",
                "tag_position"
            ]
        )

        df = (
            df.sort_values(
                ["post_id", "tag_position"]
            )
            .drop_duplicates("post_id")
        )

    # Standard dataset format

    elif {"title", "tag_name"}.issubset(df.columns):

        pass

    else:

        raise ValueError(
            f"Unsupported CSV format: {file_path.name}"
        )

    df = df[["title", "tag_name"]].copy()

    df["source"] = "new"

    df = clean_data(df)

    if df.empty:

        raise ValueError(
            f"No valid questions in {file_path.name}"
        )

    print("Original rows:", original_rows)
    print("Valid questions:", len(df))

    return df


# ==================================================
# 4. SAVE CSV SAFELY
# ==================================================

def save_csv(df, path):

    temporary_path = path.with_suffix(".tmp")

    df.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(path)


# ==================================================
# 5. ARCHIVE PROCESSED FILE
# ==================================================

def archive_file(file_path):

    file_hash = hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()[:12]

    destination = PROCESSED_DIR / (
        f"{file_path.stem}_{file_hash}.csv"
    )

    if destination.exists():

        if destination.read_bytes() == file_path.read_bytes():
            file_path.unlink()
            return

        raise ValueError(
            "Archive filename collision."
        )

    shutil.move(
        str(file_path),
        str(destination)
    )


# ==================================================
# 6. MAIN DATA INGESTION PIPELINE
# ==================================================

def main():

    INCOMING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nAUTOMATED DATA INGESTION")
    print("=" * 60)

    # Load existing historical and new data

    existing_df = clean_data(
        pd.read_csv(COMBINED_PATH)
    )

    initial_count = len(existing_df)

    initial_keys = set(
        existing_df["title_key"]
    )

    print(
        "Existing dataset questions:",
        initial_count
    )

    # Load protected evaluation dataset
    # Load and verify protected evaluation dataset

    raw_fixed_test = pd.read_csv(FIXED_TEST_PATH)

    if len(raw_fixed_test) != 409:
        raise ValueError(
            "Protected evaluation dataset size has changed."
        )

    if raw_fixed_test[["title", "tag_name"]].isna().any().any():
        raise ValueError(
            "Protected evaluation dataset contains missing values."
        )

    normalized_test = (
        raw_fixed_test[["title", "tag_name"]]
        .sort_values(["title", "tag_name"])
        .reset_index(drop=True)
    )

    evaluation_hash = hashlib.sha256(
        normalized_test.to_csv(
            index=False,
            lineterminator="\n"
        ).encode("utf-8")
    ).hexdigest()

    if evaluation_hash != EXPECTED_EVALUATION_HASH:
        raise ValueError(
            "Protected evaluation dataset integrity check failed."
        )

    print("Evaluation dataset integrity check: PASSED")

    fixed_test = clean_data(raw_fixed_test)

    if len(fixed_test) != 409:
        raise ValueError(
            "Protected evaluation dataset contains invalid questions."
        )
    protected_keys = set(
        fixed_test["title_key"]
    )

    print(
        "Protected test questions:",
        len(protected_keys)
    )

    # Discover incoming CSV files

    incoming_files = sorted(
        INCOMING_DIR.glob("*.csv")
    )

    print(
        "Incoming CSV files:",
        len(incoming_files)
    )

    dataframes = [existing_df]

    # Preserve previously quarantined conflicts

    if CONFLICT_PATH.exists():

        previous_conflicts = clean_data(
            pd.read_csv(CONFLICT_PATH)
        )

        dataframes.append(previous_conflicts)

    successful_files = []
    failed_files = []

    incoming_questions = 0

    # Process every incoming CSV file

    for file_path in incoming_files:

        print(
            "\nProcessing:",
            file_path.name
        )

        try:

            new_df = load_incoming_file(
                file_path
            )

            incoming_questions += len(new_df)

            dataframes.append(new_df)

            successful_files.append(file_path)

        except Exception as error:

            print("ERROR:", str(error))

            failed_files.append({
                "file": file_path.name,
                "error": str(error)
            })

    # Merge historical and incoming data

    combined = pd.concat(
        dataframes,
        ignore_index=True
    )

    # Detect conflicting primary tags

    tag_counts = combined.groupby(
        "title_key"
    )["tag_name"].nunique()

    conflicting_keys = set(
        tag_counts[tag_counts > 1].index
    )

    conflicts = combined[
        combined["title_key"].isin(
            conflicting_keys
        )
    ].copy()

    conflicts = conflicts.drop_duplicates(
        subset=["title_key", "tag_name"]
    )

    combined = combined[
        ~combined["title_key"].isin(
            conflicting_keys
        )
    ].copy()

    # Remove duplicate question titles

    before_deduplication = len(combined)

    combined = combined.drop_duplicates(
        subset=["title_key"],
        keep="first"
    )

    duplicates_removed = (
        before_deduplication - len(combined)
    )

    # Exclude protected questions from training

    training_df = combined[
        ~combined["title_key"].isin(
            protected_keys
        )
    ].copy()

    # Verify no data leakage

    overlap = (
        set(training_df["title_key"]) &
        protected_keys
    )

    if overlap:

        raise ValueError(
            "Data leakage detected!"
        )

    # Calculate genuinely new questions

    new_keys = (
        set(combined["title_key"]) -
        initial_keys
    )

    # Save datasets before archiving input files

    save_csv(
        conflicts[COLUMNS],
        CONFLICT_PATH
    )

    save_csv(
        combined[COLUMNS],
        COMBINED_PATH
    )

    save_csv(
        training_df[COLUMNS],
        TRAINING_PATH
    )

    # Archive successfully processed files

    for file_path in successful_files:

        archive_file(file_path)

    # Generate ingestion report

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "incoming_files": len(incoming_files),

        "successful_files": [
            file.name
            for file in successful_files
        ],

        "failed_files": failed_files,

        "previous_dataset_size": initial_count,

        "incoming_valid_questions": incoming_questions,

        "new_unique_questions": len(new_keys),

        "duplicates_removed": duplicates_removed,

        "conflicting_titles": len(conflicting_keys),

        "combined_dataset_size": len(combined),

        "protected_test_questions": len(protected_keys),

        "training_dataset_size": len(training_df),

        "unique_training_tags": int(
            training_df["tag_name"].nunique()
        ),

        "data_leakage_detected": False
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    # Print final summary

    print("\nDATA INGESTION SUMMARY")
    print("=" * 60)

    print(
        "Previous dataset size:",
        initial_count
    )

    print(
        "Incoming valid questions:",
        incoming_questions
    )

    print(
        "New unique questions:",
        len(new_keys)
    )

    print(
        "Duplicates removed:",
        duplicates_removed
    )

    print(
        "Conflicting titles:",
        len(conflicting_keys)
    )

    print(
        "Final combined dataset:",
        len(combined)
    )

    print(
        "Protected test questions:",
        len(protected_keys)
    )

    print(
        "Available training questions:",
        len(training_df)
    )

    print(
        "Unique training tags:",
        training_df["tag_name"].nunique()
    )

    print(
        "Successfully processed files:",
        len(successful_files)
    )

    print(
        "Failed files:",
        len(failed_files)
    )

    print("Data leakage check: PASSED")

    print("\nTraining dataset saved:", TRAINING_PATH)

    print("Ingestion report saved:", REPORT_PATH)

    if failed_files:

        raise SystemExit(
            "Some incoming files failed validation."
        )


if __name__ == "__main__":
    main()
