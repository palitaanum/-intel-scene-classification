"""Experiment registry. Each entry is a set of arguments for `train.run_experiment`.

    python -m src.experiments            # run every experiment that has no saved result yet
    python -m src.experiments resnet18_ft  # run selected ones
"""
import json
import sys

import pandas as pd

from . import config as C
from .train import run_experiment

EXPERIMENTS = {
    # name: config (one change at a time relative to the previous step)
    "baseline":        dict(model="simple_cnn", epochs=15, lr=1e-3, augment="none"),
    "cnn_aug":         dict(model="simple_cnn", epochs=25, lr=1e-3, augment="light"),
    "resnet18_frozen": dict(model="resnet18", epochs=6, lr=1e-3, augment="light", freeze_backbone=True),
    "resnet18_ft":     dict(model="resnet18", epochs=8, lr=3e-4, augment="light"),
    "resnet18_ft_ls":  dict(model="resnet18", epochs=8, lr=3e-4, augment="light", label_smoothing=0.1),
    "resnet18_ft_strong_ls": dict(model="resnet18", epochs=8, lr=3e-4, augment="strong", label_smoothing=0.1),
    "effnet_b0_ft_ls": dict(model="efficientnet_b0", epochs=8, lr=3e-4, augment="light", label_smoothing=0.1),
}


def result_path(name: str):
    return C.REPORTS_DIR / "runs" / f"{name}.json"


def run_or_load(name: str, force: bool = False) -> dict:
    """Train the experiment, or load its saved result if it was already run."""
    p = result_path(name)
    if p.exists() and not force:
        return json.loads(p.read_text())
    return run_experiment(name=name, **EXPERIMENTS[name])


def summary_table(names=None) -> pd.DataFrame:
    rows = []
    for name in names or EXPERIMENTS:
        if not result_path(name).exists():
            continue
        r = json.loads(result_path(name).read_text())
        c, h = r["config"], r["history"]
        i = r["best_epoch"] - 1
        rows.append({"experiment": name, "model": c["model"], "augment": c["augment"],
                     "label_smoothing": c["label_smoothing"], "frozen": c["freeze_backbone"],
                     "lr": c["lr"], "epochs": c["epochs"], "best_epoch": r["best_epoch"],
                     "train_acc": h["train_acc"][i], "val_acc": r["best_val_acc"],
                     "val_loss": h["val_loss"][i], "params_M": r["params_total"] / 1e6,
                     "time_min": r["train_time_min"]})
    return pd.DataFrame(rows).set_index("experiment")


if __name__ == "__main__":
    for n in sys.argv[1:] or EXPERIMENTS:
        r = run_or_load(n)
        print(f"== {n}: best val acc {r['best_val_acc']:.4f} (epoch {r['best_epoch']}, {r['train_time_min']} min)")
    print(summary_table().round(4).to_string())
