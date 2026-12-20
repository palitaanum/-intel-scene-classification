"""Sanity checks for the data pipeline and models. Run with: pytest -q"""
import pandas as pd
import pytest
import torch

from src import config as C
from src.data import build_loaders, load_splits
from src.models import build_model

pytestmark = pytest.mark.skipif(not C.TRAIN_DIR.exists(), reason="dataset not downloaded")


def test_splits_are_disjoint_and_complete():
    s = load_splits()
    assert not set(s["train"].path) & set(s["val"].path)
    assert not set(s["train"].path) & set(s["test"].path)
    assert len(s["test"]) == 3000
    for df in s.values():
        assert set(df["class"]) == set(C.CLASSES)
        assert all((C.ROOT / p).exists() for p in df.path.sample(50, random_state=0))


def test_split_is_stratified():
    s = load_splits()
    tr = s["train"]["class"].value_counts(normalize=True)
    va = s["val"]["class"].value_counts(normalize=True)
    assert (tr - va).abs().max() < 0.01


def test_no_exact_duplicates_between_train_and_test():
    props = pd.read_csv(C.REPORTS_DIR / "image_properties.csv").set_index("path")
    s = load_splits()
    train_md5 = set(props.loc[s["train"].path, "md5"]) | set(props.loc[s["val"].path, "md5"])
    assert not train_md5 & set(props.loc[s["test"].path, "md5"])


def test_loader_batch_shape():
    x, y = next(iter(build_loaders(batch_size=8, num_workers=0)["val"]))
    assert x.shape == (8, 3, C.IMG_SIZE, C.IMG_SIZE)
    assert y.min() >= 0 and y.max() < C.NUM_CLASSES


@pytest.mark.parametrize("name", ["simple_cnn", "resnet18", "efficientnet_b0"])
def test_model_output_shape(name):
    out = build_model(name).eval()(torch.randn(2, 3, C.IMG_SIZE, C.IMG_SIZE))
    assert out.shape == (2, C.NUM_CLASSES)


def test_frozen_backbone_trains_only_head():
    m = build_model("resnet18", freeze_backbone=True)
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable == ["fc.weight", "fc.bias"]
