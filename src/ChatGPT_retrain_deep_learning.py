
"""Retrain BiLSTM using combined historical and new data."""

from pathlib import Path
from collections import Counter
import argparse
import json
import random

import numpy as np
import pandas as pd
import joblib
import torch

from torch import nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Reuse the existing BiLSTM architecture
from ChatGPT_train_deep_learning import (
    tokenize,
    TitlesDataset,
    BiLSTMTagger,
    PAD,
    UNK
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "combined_dataset.csv"

TEST_PATH = (
    ROOT / "reports" / "retraining" /
    "held_out_test.csv"
)

BASELINE_PATH = (
    ROOT / "models" /
    "ChatGPT_ML_TFIDF_LogisticRegression.joblib"
)

MODEL_PATH = (
    ROOT / "models" / "candidates" /
    "BiLSTM_V3_combined_data.pt"
)

REPORT_PATH = (
    ROOT / "reports" / "retraining" /
    "BiLSTM_comparison.json"
)

RANDOM_STATE = 42


# ==================================================
# 2. REPRODUCIBILITY
# ==================================================

def set_seed():

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)


# ==================================================
# 3. LOAD TRAINING AND TEST DATA
# ==================================================

def title_key(series):

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )


def prepare_data():

    baseline = joblib.load(BASELINE_PATH)

    labels = (
        baseline.named_steps["classifier"]
        .classes_.tolist()
    )

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(
        subset=["title", "tag_name"]
    ).copy()

    df = df[
        df["tag_name"].isin(labels)
    ].copy()

    # Use exactly the same held-out test questions
    # as the Logistic Regression experiment.

    test_df = pd.read_csv(TEST_PATH)

    test_keys = set(title_key(test_df["title"]))

    # Prevent test questions entering training data.

    train_df = df[
        ~title_key(df["title"]).isin(test_keys)
    ].copy()

    assert not (
        set(title_key(train_df["title"])) &
        test_keys
    ), "Data leakage detected!"

    label_to_id = {
        label: index
        for index, label in enumerate(labels)
    }

    train_df["target"] = (
        train_df["tag_name"].map(label_to_id)
    )

    test_df["target"] = (
        test_df["tag_name"].map(label_to_id)
    )

    print("Supported tags:", len(labels))
    print("Training questions:", len(train_df))
    print("Testing questions:", len(test_df))
    print("Data leakage check: PASSED")

    return train_df, test_df, labels


# ==================================================
# 4. BUILD VOCABULARY
# ==================================================

def build_vocab(train_df, max_vocab):

    counts = Counter()

    for title in train_df["title"]:
        counts.update(tokenize(title))

    vocab = {
        PAD: 0,
        UNK: 1
    }

    sorted_tokens = sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0])
    )

    for token, _ in sorted_tokens[:max_vocab - 2]:
        vocab[token] = len(vocab)

    return vocab


# ==================================================
# 5. EVALUATE MODEL
# ==================================================

def evaluate_model(model, loader, device, labels):

    model.eval()

    predictions = []
    actual = []

    with torch.no_grad():

        for ids, targets in loader:

            outputs = model(ids.to(device))

            predictions.extend(
                outputs.argmax(1).cpu().tolist()
            )

            actual.extend(targets.tolist())

    evaluation_ids = sorted(set(actual))

    metrics = {
        "accuracy": float(
            accuracy_score(actual, predictions)
        ),

        "macro_f1": float(
            f1_score(
                actual,
                predictions,
                labels=evaluation_ids,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                actual,
                predictions,
                labels=evaluation_ids,
                average="weighted",
                zero_division=0
            )
        ),

        "evaluation_labels": [
            labels[i] for i in evaluation_ids
        ],

        "classification_report": classification_report(
            actual,
            predictions,
            labels=evaluation_ids,
            target_names=[
                labels[i] for i in evaluation_ids
            ],
            output_dict=True,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            actual,
            predictions,
            labels=list(range(len(labels)))
        ).tolist(),

        "confusion_matrix_labels": labels
    }

    return metrics


# ==================================================
# 6. MAIN RETRAINING PIPELINE
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=8
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    parser.add_argument(
        "--max-vocab",
        type=int,
        default=30000
    )

    args = parser.parse_args()

    set_seed()

    train_df, test_df, labels = prepare_data()

    vocab = build_vocab(
        train_df,
        args.max_vocab
    )

    print("Vocabulary size:", len(vocab))

    train_dataset = TitlesDataset(
        train_df["title"].tolist(),
        train_df["target"].tolist(),
        vocab
    )

    test_dataset = TitlesDataset(
        test_df["title"].tolist(),
        test_df["target"].tolist(),
        vocab
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Training device:", device)

    model = BiLSTMTagger(
        vocab_size=len(vocab),
        num_classes=len(labels),
        embedding_dim=96,
        hidden_dim=96,
        pad_idx=vocab[PAD]
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    criterion = nn.CrossEntropyLoss()

    history = []

    print("\nStarting BiLSTM retraining...")


    # ==============================================
    # 7. TRAIN MODEL
    # ==============================================

    for epoch in range(args.epochs):

        model.train()

        losses = []

        for ids, targets in train_loader:

            ids = ids.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(ids)

            loss = criterion(outputs, targets)

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            losses.append(loss.item())

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses))
        }

        history.append(epoch_result)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Training loss: "
            f"{epoch_result['train_loss']:.4f}",
            flush=True
        )


    # ==============================================
    # 8. FINAL EVALUATION
    # ==============================================

    # Evaluate the held-out test set only after
    # completing the predetermined training epochs.

    metrics = evaluate_model(
        model,
        test_loader,
        device,
        labels
    )

    print("\nFINAL BILSTM RESULTS")
    print("=" * 50)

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


    # ==============================================
    # 9. SAVE CANDIDATE MODEL
    # ==============================================

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "vocab": vocab,
            "labels": labels,
            "max_len": 40,
            "embedding_dim": 96,
            "hidden_dim": 96
        },
        MODEL_PATH
    )


    # ==============================================
    # 10. SAVE EVALUATION REPORT
    # ==============================================

    report = {
        "model": "BiLSTM V3 - Combined data",
        "architecture": "Embedding + BiLSTM + Linear",
        "random_state": RANDOM_STATE,
        "supported_labels": labels,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "vocab_size": len(vocab),
        "device": str(device),
        "epochs": args.epochs,
        "history": history,
        "metrics": metrics
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nCandidate model saved:", MODEL_PATH)

    print("Evaluation report saved:", REPORT_PATH)

    print("Original models remain unchanged.")


if __name__ == "__main__":
    main()
