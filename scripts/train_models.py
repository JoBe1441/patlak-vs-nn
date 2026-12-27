#!/usr/bin/env python3
"""Train the networks on data/sim_100k.npz and save them to checkpoints/.

Usage: python scripts/train_models.py [mlp] [cnn]   (default: both)
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import load_dataset
from src.models import CNN1D, MLP, train_model

MODELS = {"mlp": MLP, "cnn": CNN1D}

if __name__ == "__main__":
    d = load_dataset(ROOT / "data" / "sim_100k.npz")
    X, y, train, val = d["X"], d["y"], d["train"], d["val"]
    for name in sys.argv[1:] or MODELS:
        reg, hist = train_model(MODELS[name], X[train], y[train], X[val], y[val])
        reg.save(ROOT / "checkpoints" / f"{name}.pt", hist)
        best = int(np.argmin(hist["val"]))
        print(f"{name}: best epoch {best + 1} of {len(hist['val'])}, "
              f"val loss {hist['val'][best]:.5f}")
