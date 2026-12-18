
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

OLD_DATA = ROOT / "stackoverflow_posts.csv"
NEW_DATA = ROOT / "stackoverflow_questions_new.csv"
OUTPUT_DIR = ROOT / "data"


def load_old_data():
    df = pd.read_csv(OLD_DATA)

    df = df.dropna(
        subset=["post_id", "title", "tag_name", "tag_position"]
    )

    df = (
        df.sort_values(["post_id", "tag_position"])
        .drop_duplicates("post_id", keep="first")
    )

    df = df[["title", "tag_name"]].copy()
    df["source"] = "old"

    return df


def load_new_data():
    df = pd.read_csv(NEW_DATA, sep=";")

    df = df[["question", "tag1"]].rename(
        columns={
            "question": "title",
            "tag1": "tag_name"
        }
    )

    df["source"] = "new"

    return df


def clean_data(df):
    df = df.dropna(subset=["title", "tag_name"]).copy()

    df["title"] = df["title"].astype(str).str.strip()
    df["tag_name"] = df["tag_name"].astype(str).str.strip().str.lower()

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


def main():
    old_df = clean_data(load_old_data())
    new_df = clean_data(load_new_data())

    print("Old dataset questions:", len(old_df))
    print("New dataset questions:", len(new_df))

    overlap = set(old_df["title_key"]) & set(new_df["title_key"])

    print("Overlapping question titles:", len(overlap))

    combined = pd.concat(
        [old_df, new_df],
        ignore_index=True
    )

    print("Combined rows before deduplication:", len(combined))

    # Remove titles with conflicting primary tags
    tag_counts = combined.groupby("title_key")["tag_name"].nunique()

    conflicting_titles = tag_counts[tag_counts > 1].index

    print("Conflicting question titles:", len(conflicting_titles))

    combined = combined[
        ~combined["title_key"].isin(conflicting_titles)
    ]

    # Remove duplicate question titles
    combined = combined.drop_duplicates(
        subset=["title_key"],
        keep="last"
    )

    print("Final clean questions:", len(combined))
    print("Unique primary tags:", combined["tag_name"].nunique())

    print("\nTop 15 primary tags:")
    print(combined["tag_name"].value_counts().head(15))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "combined_dataset.csv"

    combined[["title", "tag_name", "source"]].to_csv(
        output_path,
        index=False
    )

    print("\nSaved cleaned dataset:", output_path)


if __name__ == "__main__":
    main()
