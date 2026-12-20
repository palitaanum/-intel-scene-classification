"""Exploratory helpers: per-image properties, corruption and duplicate checks."""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from . import config as C


def _inspect(path: str) -> dict:
    out = {"path": path, "ok": True, "width": None, "height": None, "mode": None,
           "md5": None, "phash": None, "mean_r": None, "mean_g": None, "mean_b": None,
           "brightness": None, "is_gray": None}
    full = C.ROOT / path
    try:
        out["md5"] = hashlib.md5(full.read_bytes()).hexdigest()
        with Image.open(full) as im:
            im.verify()
        with Image.open(full) as im:
            out["width"], out["height"], out["mode"] = im.width, im.height, im.mode
            out["phash"] = str(imagehash.phash(im))
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        m = arr.reshape(-1, 3).mean(0)
        out["mean_r"], out["mean_g"], out["mean_b"] = map(float, m)
        out["brightness"] = float(arr.mean())
        # an RGB file whose three channels are identical is effectively grayscale
        out["is_gray"] = bool(np.abs(arr[..., 0] - arr[..., 1]).max() < 0.02
                              and np.abs(arr[..., 1] - arr[..., 2]).max() < 0.02)
    except Exception as e:  # corrupted / unreadable file
        out["ok"] = False
        out["error"] = repr(e)
    return out


def image_properties(df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    """Open every image once and collect size, mode, hashes and colour statistics."""
    with ThreadPoolExecutor(workers) as ex:
        props = pd.DataFrame(list(ex.map(_inspect, df["path"])))
    return df.merge(props, on="path")


def duplicate_groups(props: pd.DataFrame, key: str = "md5") -> pd.DataFrame:
    """Rows whose `key` hash appears more than once, with group-level flags."""
    d = props[props.duplicated(key, keep=False)].copy()
    g = d.groupby(key)
    d["group_size"] = g["path"].transform("size")
    d["cross_split"] = g["source"].transform("nunique") > 1
    d["label_conflict"] = g["class"].transform("nunique") > 1
    return d.sort_values([key, "source"])
