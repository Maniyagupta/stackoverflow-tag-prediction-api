"""Predict likely primary Stack Overflow tags using the trained ML model."""
from pathlib import Path
import argparse
import joblib
ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "ChatGPT_ML_TFIDF_LogisticRegression.joblib"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("title", nargs="+", help="Stack Overflow question title")
    p.add_argument("--top-k", type=int, default=5)
    a = p.parse_args()
    if not MODEL.exists():
        raise SystemExit("Model not found. Run python src/ChatGPT_train_ml.py first.")
    model = joblib.load(MODEL)
    title = " ".join(a.title)
    probs = model.predict_proba([title])[0]
    classes = model.named_steps["classifier"].classes_
    for i in probs.argsort()[::-1][:a.top_k]:
        print(f"{classes[i]}\t{probs[i]:.4f}")
if __name__ == "__main__": main()
