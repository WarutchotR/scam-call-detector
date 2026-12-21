"""Measure the scam detector on a labelled CSV (columns: text, label).

    python scripts/eval_benchmark.py path/to/benchmark.csv path/to/checkpoint

Labels may be 0/1 or SAFE/SCAM. A sentence counts as scam only when the pipeline's
decision rule (app/text_utils.py: score >= 0.75 for LABEL_1 / SCAM) says SCAM.
Prints accuracy, precision, recall, F1 for the SCAM class and the confusion matrix.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.text_utils import verdict_from_prediction  # noqa: E402


def main(csv_path, model_path):
    df = pd.read_csv(csv_path)
    labels = df["label"]
    y = labels.map({"SAFE": 0, "SCAM": 1}).astype(int) if labels.dtype == object else labels.astype(int)

    clf = pipeline("text-classification", model=model_path, tokenizer=model_path,
                   device=0 if torch.cuda.is_available() else -1)
    out = clf(df["text"].tolist(), truncation=True, max_length=256, batch_size=16)
    pred = [1 if verdict_from_prediction(o["label"], o["score"]) == "SCAM" else 0 for o in out]

    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", pos_label=1)
    print(json.dumps({
        "rows": len(y), "scam_rows": int(y.sum()),
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "confusion_matrix [[TN, FP], [FN, TP]]": confusion_matrix(y, pred).tolist(),
    }, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
