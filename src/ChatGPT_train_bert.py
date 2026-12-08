"""Fine-tune a pretrained BERT model for Stack Overflow primary-tag prediction.
Run after installing requirements-bert.txt. First run downloads bert-base-uncased.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          Trainer, TrainingArguments, DataCollatorWithPadding)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "ChatGPT_DeepLearning_BERT"
REPORT = ROOT / "reports" / "ChatGPT_BERT_metrics.json"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "stackoverflow_posts.csv")
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--model-name", default="bert-base-uncased")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=96)
    args = ap.parse_args()

    df = pd.read_csv(args.data).dropna(subset=["post_id", "tag_name", "tag_position", "title"])
    df = df.sort_values(["post_id", "tag_position"]).drop_duplicates("post_id")
    labels = df.tag_name.value_counts().head(args.top_n).index.tolist()
    df = df[df.tag_name.isin(labels)].copy()
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}
    df["label"] = df.tag_name.map(label2id)
    train_df, test_df = train_test_split(df[["title", "label"]], test_size=.2,
                                         random_state=42, stratify=df["label"])
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    def tokenize(batch):
        return tokenizer(batch["title"], truncation=True, max_length=args.max_length)
    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True)).map(tokenize, batched=True)
    test_ds = Dataset.from_pandas(test_df.reset_index(drop=True)).map(tokenize, batched=True)
    train_ds = train_ds.remove_columns(["title"])
    test_ds = test_ds.remove_columns(["title"])
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(labels), label2id=label2id, id2label=id2label)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    def compute_metrics(eval_pred):
        logits, gold = eval_pred
        pred = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(gold, pred),
                "macro_f1": f1_score(gold, pred, average="macro"),
                "weighted_f1": f1_score(gold, pred, average="weighted")}
    training_args = TrainingArguments(
        output_dir=str(ROOT / "models" / "ChatGPT_BERT_checkpoints"),
        num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, learning_rate=2e-5,
        weight_decay=.01, evaluation_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        greater_is_better=True, logging_steps=50, report_to="none", seed=42)
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds,
                      eval_dataset=test_ds, tokenizer=tokenizer,
                      data_collator=collator, compute_metrics=compute_metrics)
    trainer.train()
    result = trainer.evaluate()
    pred_output = trainer.predict(test_ds)
    pred = np.argmax(pred_output.predictions, axis=-1)
    report = {
        "task": "predict primary Stack Overflow tag from title",
        "model": args.model_name, "fine_tuned": True,
        "labels": labels, "n_posts_used": int(len(df)),
        "n_train": int(len(train_df)), "n_test": int(len(test_df)),
        "metrics": {k: float(v) for k, v in result.items() if isinstance(v, (int, float))},
        "classification_report": classification_report(test_df.label, pred,
            labels=list(range(len(labels))), target_names=labels,
            output_dict=True, zero_division=0)
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(MODEL_DIR)); tokenizer.save_pretrained(str(MODEL_DIR))
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    print(f"Saved fine-tuned BERT model to {MODEL_DIR}")

if __name__ == "__main__":
    main()
