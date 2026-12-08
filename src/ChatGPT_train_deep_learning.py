"""Train a PyTorch BiLSTM deep-learning classifier for Stack Overflow tags."""
from pathlib import Path
import argparse, json, re, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ChatGPT_DeepLearning_BiLSTM.pt"
REPORT_PATH = ROOT / "reports" / "ChatGPT_BiLSTM_metrics.json"
PAD, UNK = "<PAD>", "<UNK>"
def tokenize(text): return re.findall(r"[a-z0-9+#.]+", str(text).lower())
class TitlesDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=40):
        self.texts, self.labels, self.vocab, self.max_len = list(texts), list(labels), vocab, max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        ids = [self.vocab.get(t, self.vocab[UNK]) for t in tokenize(self.texts[i])][:self.max_len]
        ids = ids or [self.vocab[UNK]]
        ids += [self.vocab[PAD]] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(int(self.labels[i]), dtype=torch.long)
class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim=96, hidden_dim=96, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(.35)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)
    def forward(self, input_ids):
        _, (hidden, _) = self.lstm(self.embedding(input_ids))
        pooled = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(self.dropout(pooled))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "stackoverflow_posts.csv")
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-vocab", type=int, default=30000)
    args = ap.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    df = pd.read_csv(args.data).dropna(subset=["post_id", "tag_name", "tag_position", "title"])
    df = df.sort_values(["post_id", "tag_position"]).drop_duplicates("post_id")
    labels = df.tag_name.value_counts().head(args.top_n).index.tolist()
    df = df[df.tag_name.isin(labels)].copy()
    label_to_id = {label: i for i, label in enumerate(labels)}
    df["target"] = df.tag_name.map(label_to_id)
    train_df, test_df = train_test_split(df[["title", "target"]], test_size=.2, random_state=42, stratify=df["target"])
    counts = {}
    for title in train_df.title:
        for token in tokenize(title): counts[token] = counts.get(token, 0) + 1
    vocab = {PAD: 0, UNK: 1}
    for token, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:args.max_vocab-2]: vocab[token] = len(vocab)
    train_ds = TitlesDataset(train_df.title.tolist(), train_df.target.tolist(), vocab)
    test_ds = TitlesDataset(test_df.title.tolist(), test_df.target.tolist(), vocab)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiLSTMTagger(len(vocab), len(labels), pad_idx=vocab[PAD]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(); history = []
    for epoch in range(args.epochs):
        model.train(); losses = []
        for ids, y in train_loader:
            ids, y = ids.to(device), y.to(device)
            optimizer.zero_grad(); loss = criterion(model(ids), y)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); losses.append(loss.item())
        model.eval(); preds, gold = [], []
        with torch.no_grad():
            for ids, y in test_loader:
                preds.extend(model(ids.to(device)).argmax(1).cpu().tolist()); gold.extend(y.tolist())
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "accuracy": float(accuracy_score(gold, preds)), "macro_f1": float(f1_score(gold, preds, average="macro"))}
        history.append(row); print(row)
    report = {"architecture": "PyTorch Embedding + bidirectional LSTM + linear classifier", "labels": labels, "n_posts_used": int(len(df)), "n_train": int(len(train_df)), "n_test": int(len(test_df)), "device": str(device), "epochs": args.epochs, "history": history, "final_classification_report": classification_report(gold, preds, labels=list(range(len(labels))), target_names=labels, output_dict=True, zero_division=0)}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True); REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "vocab": vocab, "labels": labels, "max_len": 40, "embedding_dim": 96, "hidden_dim": 96}, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved deep-learning model: {MODEL_PATH}")
if __name__ == "__main__": main()
