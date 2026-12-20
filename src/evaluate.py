"""Evaluation: predictions, metrics, confusion matrix and error analysis helpers.

    python -m src.evaluate --name baseline --split test
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from torch.utils.data import DataLoader

from . import config as C
from .data import SceneDataset, build_transforms, load_splits
from .models import build_model
from .utils import get_device


def load_checkpoint(name: str, device=None):
    device = device or get_device()
    ckpt = torch.load(C.CKPT_DIR / f"{name}.pt", map_location=device)
    cfg = ckpt["config"]
    model = build_model(cfg["model"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


@torch.no_grad()
def predict(name: str, split: str = "test", batch_size: int = 128, num_workers: int = 4) -> pd.DataFrame:
    """Return the split DataFrame with `pred`, `conf` and per-class probability columns."""
    device = get_device()
    model, cfg = load_checkpoint(name, device)
    df = load_splits()[split].copy()
    _, eval_tf = build_transforms(cfg["img_size"])
    loader = DataLoader(SceneDataset(df, eval_tf), batch_size=batch_size, num_workers=num_workers)
    probs = torch.cat([model(x.to(device)).softmax(1).cpu() for x, _ in loader]).numpy()
    df["pred"] = probs.argmax(1)
    df["pred_class"] = [C.CLASSES[i] for i in df["pred"]]
    df["conf"] = probs.max(1)
    df["correct"] = df["pred"] == df["label"]
    for i, c in enumerate(C.CLASSES):
        df[f"p_{c}"] = probs[:, i]
    return df


def compute_metrics(df: pd.DataFrame) -> dict:
    y, p = df["label"], df["pred"]
    return {
        "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro"),
        "report": classification_report(y, p, target_names=C.CLASSES, output_dict=True),
        "confusion_matrix": confusion_matrix(y, p).tolist(),
    }


def top_confusions(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Most frequent (true -> predicted) error pairs."""
    err = df[~df["correct"]]
    out = err.groupby(["class", "pred_class"]).size().sort_values(ascending=False).head(k)
    return out.rename("count").reset_index().rename(columns={"class": "true"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    a = p.parse_args()
    df = predict(a.name, a.split)
    m = compute_metrics(df)
    print(f"{a.name} on {a.split}: accuracy {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f}")
    print(pd.DataFrame(m["report"]).T.round(3))
    print(top_confusions(df))
    out = C.REPORTS_DIR / "runs" / f"{a.name}_{a.split}_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2))
    df.to_csv(C.REPORTS_DIR / "runs" / f"{a.name}_{a.split}_predictions.csv", index=False)


if __name__ == "__main__":
    main()
