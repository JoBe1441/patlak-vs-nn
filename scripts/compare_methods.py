#!/usr/bin/env python3
"""Compare Patlak, neural networks and the nonlinear 2TCM fit on the test set."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import PARAM_MEAN, SC_LEVELS, load_dataset, make_dataset
from src.fit_2tcm import ki_from_fit
from src.frames import frame_midpoints, frame_schedule
from src.input_function import FENG, feng_input
from src.models import KiRegressor
from src.patlak import patlak

RESULTS = ROOT / "results"
STARTS, ENDS = frame_schedule()
T = np.arange(0.0, 60.005, 0.01)
N_SHIFT = 10_000

STYLE = {
    "Patlak t*=10": dict(color="#7fa8cc", marker="o"),
    "Patlak t*=20": dict(color="#1f4e79", marker="o"),
    "MLP": dict(color="#b85c38", marker="s"),
    "CNN": dict(color="#d9a441", marker="s"),
    "2TCM fit": dict(color="#555555", marker="^"),
}

# Test sets the networks were not trained for: (mean K1, k2, k3), input function
SHIFTS = {
    "Input amplitude +10%": (
        PARAM_MEAN,
        {k: v * 1.1 if k.startswith("A") else v for k, v in FENG.items()},
    ),
    "Slower clearance (l3 x 0.7)": (PARAM_MEAN, {**FENG, "l3": 0.7 * FENG["l3"]}),
    "Low trapping (k3 x 0.3)": (PARAM_MEAN * [1, 1, 0.3], FENG),
    "High trapping (k3 x 2)": (PARAM_MEAN * [1, 1, 2], FENG),
}


def predict_all(X, cp, nets) -> dict[str, np.ndarray]:
    """Ki estimates of Patlak and the networks for the same curves."""
    t_mid = frame_midpoints(STARTS, ENDS)
    X64 = X.astype(float)
    out = {
        f"Patlak t*={ts:.0f}": np.array([patlak(t_mid, x, T, cp, ts)[0] for x in X64])
        for ts in (10.0, 20.0)
    }
    out.update({name: net.predict(X) for name, net in nets.items()})
    return out


def fit_all(X, cp) -> np.ndarray:
    """Nonlinear 2TCM fit for every curve, spread over CPU cores."""
    fit = partial(ki_from_fit, t=T, cp=cp, starts=STARTS, ends=ENDS)
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        return np.array(list(pool.map(fit, X.astype(float), chunksize=100)))


def metrics(ki_hat, ki) -> dict[str, float]:
    """RMSE and median |error| in 1/min; bias and SD in % of the mean true Ki."""
    err = ki_hat - ki
    return dict(
        rmse=np.sqrt(np.mean(err**2)),
        median_abs_err=np.median(np.abs(err)),
        bias_pct=100 * err.mean() / ki.mean(),
        sd_pct=100 * err.std() / ki.mean(),
        n=len(ki),
    )


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(RESULTS / name, dpi=150)
    plt.close()
    print(f"wrote results/{name}")


def plot_training(histories) -> None:
    fig, axes = plt.subplots(1, len(histories), figsize=(10, 4), sharey=True)
    for ax, (name, h) in zip(axes, histories.items()):
        epochs = np.arange(1, len(h["val"]) + 1)
        ax.plot(epochs, h["train"], color="#888888", label="training")
        ax.plot(epochs, h["val"], color="#1f4e79", label="validation")
        ax.axvline(np.argmin(h["val"]) + 1, color="#b85c38", ls="--", label="best epoch")
        ax.set(yscale="log", xlabel="Epoch", title=name)
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("MSE (standardized Ki)")
    savefig("03_training_curves.png")


def plot_noise(df) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for name, sub in df.groupby("method", sort=False):
        axes[0].plot(sub["sc"], sub["rmse"], label=name, **STYLE[name])
        axes[1].plot(sub["sc"], sub["bias_pct"], label=name, **STYLE[name])
    axes[1].axhline(0, color="black", lw=0.8)
    axes[0].set(ylabel="RMSE of Ki [1/min]", title="Error vs noise")
    axes[1].set(ylabel="Bias [% of mean Ki]", title="Bias vs noise")
    for ax in axes:
        ax.set_xlabel("Noise scale Sc")
        ax.grid(True, alpha=0.3)
    axes[0].legend()
    savefig("03_rmse_bias_vs_noise.png")


def plot_scatter(preds, ki, mask) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharex=True, sharey=True)
    top = ki[mask].max() * 1.05
    for ax, name in zip(axes, ("Patlak t*=10", "MLP", "CNN", "2TCM fit")):
        ax.scatter(ki[mask], preds[name][mask], s=4, alpha=0.3, color=STYLE[name]["color"])
        ax.plot([0, top], [0, top], color="black", lw=0.8)
        ax.set(title=name, xlabel="True Ki [1/min]")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Estimated Ki [1/min]")
    fig.suptitle("Test curves at Sc=1.0")
    savefig("03_scatter.png")


def plot_shift(df) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    cases = list(dict.fromkeys(df["case"]))
    names = list(dict.fromkeys(df["method"]))
    for j, name in enumerate(names):
        sub = df[df["method"] == name]
        pos = np.arange(len(cases)) + (j - (len(names) - 1) / 2) * 0.2
        for ax, col in zip(axes, ("rmse", "bias_pct")):
            ax.barh(pos, sub[col], height=0.18, color=STYLE[name]["color"], label=name)
    axes[0].set_yticks(np.arange(len(cases)), cases)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="RMSE of Ki [1/min]", title="Error under distribution shift")
    axes[1].set(xlabel="Bias [% of mean Ki]", title="Bias under distribution shift")
    axes[1].axvline(0, color="black", lw=0.8)
    for ax in axes:
        ax.grid(True, axis="x", alpha=0.3)
    axes[0].legend()
    savefig("03_distribution_shift.png")


def main() -> None:
    d = load_dataset(ROOT / "data" / "sim_100k.npz")
    test = d["test"]
    X, y, sc = d["X"][test], d["y"][test], d["sc"][test]
    nets, histories = {}, {}
    for name in ("MLP", "CNN"):
        path = ROOT / "checkpoints" / f"{name.lower()}.pt"
        nets[name], histories[name] = KiRegressor.load(path)

    cp = feng_input(T)
    preds = predict_all(X, cp, nets)
    shift_rows = [
        dict(case="Reference (test set)", method=m, **metrics(p, y)) for m, p in preds.items()
    ]
    preds["2TCM fit"] = fit_all(X, cp)
    print("failed 2TCM fits:", int(np.isnan(preds["2TCM fit"]).sum()))

    df = pd.DataFrame(
        dict(sc=level, method=m, **metrics(p[sc == level], y[sc == level]))
        for m, p in preds.items()
        for level in SC_LEVELS
    )
    df.to_csv(RESULTS / "metrics.csv", index=False)
    print(df.to_string())

    for i, (case, (mean, feng)) in enumerate(SHIFTS.items()):
        s = make_dataset(N_SHIFT, seed=100 + i, param_mean=mean, input_params=feng)
        shifted = predict_all(s["X"], feng_input(T, feng), nets)
        shift_rows += [
            dict(case=case, method=m, **metrics(p, s["y"])) for m, p in shifted.items()
        ]
    shift = pd.DataFrame(shift_rows)
    shift.to_csv(RESULTS / "distribution_shift.csv", index=False)
    print(shift.to_string())

    plot_training(histories)
    plot_noise(df)
    plot_scatter(preds, y, sc == 1.0)
    plot_shift(shift)


if __name__ == "__main__":
    main()
