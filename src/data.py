"""Dataset indexing, train/val/test splitting, transforms and dataloaders."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config as C


def scan_folder(root: Path, source: str) -> pd.DataFrame:
    """Index a `root/<class>/<image>` folder into a DataFrame."""
    rows = []
    for label, cls in enumerate(C.CLASSES):
        for p in sorted((root / cls).glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"path": str(p.relative_to(C.ROOT)), "class": cls,
                             "label": label, "source": source})
    return pd.DataFrame(rows)


def make_splits(val_fraction: float = C.VAL_FRACTION, seed: int = C.SEED,
                drop_paths: set | None = None) -> dict[str, pd.DataFrame]:
    """Stratified train/val split of seg_train; seg_test is kept as the held-out test set.

    `drop_paths` lets us exclude files found problematic in the EDA
    (e.g. train images duplicated in the test set).
    """
    full = scan_folder(C.TRAIN_DIR, "seg_train")
    test = scan_folder(C.TEST_DIR, "seg_test")
    if drop_paths:
        full = full[~full["path"].isin(drop_paths)]
    train, val = train_test_split(full, test_size=val_fraction, stratify=full["label"],
                                  random_state=seed)
    splits = {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
              "test": test.reset_index(drop=True)}
    C.SPLITS_DIR.mkdir(exist_ok=True)
    for name, df in splits.items():
        df.to_csv(C.SPLITS_DIR / f"{name}.csv", index=False)
    return splits


def load_splits() -> dict[str, pd.DataFrame]:
    return {n: pd.read_csv(C.SPLITS_DIR / f"{n}.csv") for n in ("train", "val", "test")}


class SceneDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(C.ROOT / self.paths[i]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[i]


def build_transforms(img_size: int = C.IMG_SIZE, augment: str = "none"):
    """augment: 'none' | 'light' (flip + small crop jitter) | 'strong' (+ color jitter, rotation)."""
    norm = T.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD)
    eval_tf = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), norm])
    if augment == "none":
        train_tf = eval_tf
    elif augment == "light":
        train_tf = T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(), T.ToTensor(), norm])
    elif augment == "strong":
        train_tf = T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(), T.RandomRotation(10),
            T.ColorJitter(0.2, 0.2, 0.2, 0.02), T.ToTensor(), norm])
    else:
        raise ValueError(augment)
    return train_tf, eval_tf


def build_loaders(img_size: int = C.IMG_SIZE, augment: str = "none", batch_size: int = 64,
                  num_workers: int = 4) -> dict[str, DataLoader]:
    splits = load_splits()
    train_tf, eval_tf = build_transforms(img_size, augment)
    kw = dict(batch_size=batch_size, num_workers=num_workers,
              persistent_workers=num_workers > 0)
    return {
        "train": DataLoader(SceneDataset(splits["train"], train_tf), shuffle=True, **kw),
        "val": DataLoader(SceneDataset(splits["val"], eval_tf), shuffle=False, **kw),
        "test": DataLoader(SceneDataset(splits["test"], eval_tf), shuffle=False, **kw),
    }
