"""Train a classical ML Stack Overflow title-to-tag classifier."""
from pathlib import Path
import argparse, json
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "stackoverflow_posts.csv"
MODEL_PATH = ROOT / "models" / "ChatGPT_ML_TFIDF_LogisticRegression.joblib"
REPORT_PATH = ROOT / "reports" / "ChatGPT_ML_metrics.json"

def prepare_data(path: Path, top_n: int = 15):
    df = pd.read_csv(path)
    required = {"post_id", "tag_name", "tag_position", "title"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.dropna(subset=["post_id", "tag_name", "tag_position", "title"])
    # Each post can have multiple tags. Use tag_position=0 as its primary label.
    df = (df.sort_values(["post_id", "tag_position"])
            .drop_duplicates("post_id", keep="first"))
    counts = df.tag_name.value_counts()
    labels = counts.head(top_n).index.tolist()
    df = df[df.tag_name.isin(labels)].copy()
    return df["title"].astype(str), df["tag_name"].astype(str), labels

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--top-n", type=int, default=15)
    args = parser.parse_args()
    X, y, labels = prepare_data(args.data, args.top_n)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  max_features=150_000, strip_accents="unicode",
                                  sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced",
                                           solver="lbfgs", C=4.0))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "task": "predict primary Stack Overflow tag from title",
        "algorithm": "TF-IDF + LogisticRegression",
        "random_state": 42,
        "top_n_classes": args.top_n,
        "labels": labels,
        "n_posts_used": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted")),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist()
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ["n_posts_used", "n_train", "n_test", "accuracy", "macro_f1", "weighted_f1"]}, indent=2))
    print(f"Saved model: {MODEL_PATH}\nSaved report: {REPORT_PATH}")

if __name__ == "__main__":
    main()
