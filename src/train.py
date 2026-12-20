"""Training loop. Usable from notebooks (`run_experiment`) or the CLI:

    python -m src.train --name baseline --model simple_cnn --epochs 15
    python -m src.train --name resnet18_ft --model resnet18 --augment light --lr 3e-4
"""
import argparse
import json
import time

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from . import config as C
from .data import build_loaders
from .models import build_model, count_parameters
from .utils import get_device, set_seed


def run_epoch(model, loader, criterion, device, optimizer=None, desc=""):
    """One pass over `loader`; trains if an optimizer is given, otherwise evaluates."""
    train = optimizer is not None
    model.train(train)
    loss_sum, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, desc=desc, leave=False):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return loss_sum / n, correct / n


def run_experiment(name: str, model: str = "simple_cnn", epochs: int = 15, lr: float = 1e-3,
                   weight_decay: float = 1e-4, batch_size: int = 64, img_size: int = C.IMG_SIZE,
                   augment: str = "none", label_smoothing: float = 0.0,
                   freeze_backbone: bool = False, scheduler: str = "cosine",
                   num_workers: int = 4, seed: int = C.SEED) -> dict:
    """Train a model, keep the checkpoint with the best validation accuracy, save the history.

    The test set is never touched here; model selection uses the validation split only.
    """
    cfg = {k: v for k, v in locals().items()}
    set_seed(seed)
    device = get_device()
    loaders = build_loaders(img_size, augment, batch_size, num_workers)
    net = build_model(model, freeze_backbone=freeze_backbone).to(device)
    total, trainable = count_parameters(net)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr,
                            weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs) if scheduler == "cosine" else None

    C.CKPT_DIR.mkdir(exist_ok=True)
    (C.REPORTS_DIR / "runs").mkdir(parents=True, exist_ok=True)
    ckpt_path = C.CKPT_DIR / f"{name}.pt"
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_acc, best_epoch, t0 = 0.0, 0, time.time()
    print(f"[{name}] {model} on {device} | params: {total:,} (trainable {trainable:,})")
    for ep in range(1, epochs + 1):
        tl, ta = run_epoch(net, loaders["train"], criterion, device, opt, f"train {ep}")
        vl, va = run_epoch(net, loaders["val"], eval_criterion, device, desc=f"val {ep}")
        hist["lr"].append(opt.param_groups[0]["lr"])
        if sched:
            sched.step()
        for k, v in zip(("train_loss", "train_acc", "val_loss", "val_acc"), (tl, ta, vl, va)):
            hist[k].append(v)
        flag = ""
        if va > best_acc:
            best_acc, best_epoch, flag = va, ep, " *"
            torch.save({"model": net.state_dict(), "config": cfg, "epoch": ep, "val_acc": va}, ckpt_path)
        print(f"epoch {ep:2d}/{epochs} | train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}{flag}")

    result = {"name": name, "config": cfg, "history": hist, "best_val_acc": best_acc,
              "best_epoch": best_epoch, "params_total": total, "params_trainable": trainable,
              "train_time_min": round((time.time() - t0) / 60, 2), "device": str(device)}
    with open(C.REPORTS_DIR / "runs" / f"{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="simple_cnn",
                   choices=["simple_cnn", "resnet18", "resnet50", "efficientnet_b0"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--img-size", type=int, default=C.IMG_SIZE)
    p.add_argument("--augment", default="none", choices=["none", "light", "strong"])
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--scheduler", default="cosine", choices=["cosine", "none"])
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=C.SEED)
    r = run_experiment(**vars(p.parse_args()))
    print(f"best val acc {r['best_val_acc']:.4f} at epoch {r['best_epoch']} ({r['train_time_min']} min)")


if __name__ == "__main__":
    main()
