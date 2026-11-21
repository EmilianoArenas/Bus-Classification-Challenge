"""Shared paths, constants and helpers."""
from pathlib import Path
import random

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEAT_DIR = ROOT / "features"
SUB_DIR = ROOT / "submissions"
CLASSES = ["not_bus", "bus_generic", "RTP", "CONGEsa", "corredor"]
SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_split(name: str) -> pd.DataFrame:
    """Return the csv for train/test/extra with an added absolute `path` column."""
    df = pd.read_csv(ROOT / f"{name}.csv")
    df["path"] = [str(ROOT / name / i) for i in df["id"]]
    return df


def all_images() -> pd.DataFrame:
    """train + test + extra in a fixed order, with a `split` column."""
    parts = []
    for name in ("train", "test", "extra"):
        d = load_split(name)
        d["split"] = name
        parts.append(d)
    return pd.concat(parts, ignore_index=True)
