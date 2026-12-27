#!/usr/bin/env python3
"""Simulate the training dataset and save it to data/sim_100k.npz."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import make_dataset, save_dataset

N = 100_000
SEED = 0

if __name__ == "__main__":
    path = ROOT / "data" / "sim_100k.npz"
    data = make_dataset(N, seed=SEED)
    save_dataset(path, data)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print("split:", {k: len(data[k]) for k in ("train", "val", "test")})
