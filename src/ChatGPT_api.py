

"""FastAPI service for Stack Overflow tag prediction."""

from pathlib import Path
import io

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ChatGPT_ML_TFIDF_LogisticRegression.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError("Trained ML model not found.")

model = joblib.load(MODEL_PATH)
classes = model.named_steps["classifier"].classes_

app = FastAPI(
    title="Stack Overflow Tag Prediction API",
    description="Predict tags for single questions or uploaded CSV files.",
    version="1.0.0",
)


class QuestionRequest(BaseModel):
    title: str = Field(min_length=5, max_length=500)
    top_k: int = Field(default=5, ge=1, le=15)


def predict_title(title: str, top_k: int):
    probabilities = model.predict_proba([title])[0]
    indices = probabilities.argsort()[::-1][:top_k]

    return [
        {
            "tag": str(classes[i]),
            "probability": round(float(probabilities[i]), 4),
        }
        for i in indices
    ]


@app.get("/")
def home():
    return {"message": "Stack Overflow Tag Prediction API is running!"}


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


# SINGLE QUESTION ENDPOINT
@app.post("/predict")
def predict(request: QuestionRequest):
    title = request.title.strip()

    if not title:
        raise HTTPException(status_code=400, detail="Question title cannot be empty.")

    return {
        "question": title,
        "predictions": predict_title(title, request.top_k),
    }


# BATCH CSV ENDPOINT
@app.post("/predict/batch")
async def predict_batch(
    file: UploadFile = File(...),
    top_k: int = 5,
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    if top_k < 1 or top_k > 15:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 15."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Maximum size is 10 MB."
        )

    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read CSV file."
        )

    if "title" not in df.columns:
        raise HTTPException(
            status_code=400,
            detail="CSV must contain a column named 'title'."
        )

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV has no rows.")

    if len(df) > 10000:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10,000 questions per upload."
        )

    results = []

    for index, value in enumerate(df["title"]):
        if pd.isna(value) or not str(value).strip():
            results.append({
                "row": index + 1,
                "question": None,
                "predictions": [],
                "error": "Missing question title."
            })
            continue

        title = str(value).strip()

        if len(title) > 500:
            results.append({
                "row": index + 1,
                "question": title[:500],
                "predictions": [],
                "error": "Question title exceeds 500 characters."
            })
            continue

        results.append({
            "row": index + 1,
            "question": title,
            "predictions": predict_title(title, top_k),
        })

    return {
        "filename": file.filename,
        "total_questions": len(results),
        "results": results,
    }
