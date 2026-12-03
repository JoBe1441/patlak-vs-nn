#!/usr/bin/env python3
"""Generate Week-1/Week-2 figures and the Patlak bias/variance table."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compartment import ki_true, tissue_tac
from src.frames import frame_average, frame_midpoints, frame_schedule
from src.input_function import feng_input
from src.noise import add_noise
from src.patlak import patlak, patlak_xy

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Mean kinetic parameters from the Relative-Patlak literature
K1, K2, K3 = 0.81, 0.38, 0.10
DT = 0.01
T_MAX = 60.0
SC_LEVELS = [0.0, 0.1, 0.3, 1.0]
T_STARS = [10.0, 20.0, 30.0]
N_REALIZATIONS = 1000


def fine_grid() -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0.0, T_MAX + DT / 2.0, DT)
    return t, feng_input(t)


def savefig(name: str) -> None:
    path = RESULTS / name
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"wrote {path}")


def plot_feng() -> None:
    t, cp = fine_grid()
    plt.figure(figsize=(7, 4))
    plt.plot(t, cp, color="#1f4e79", lw=2)
    plt.xlabel("Time [min]")
    plt.ylabel("Cp [µCi/mL]")
    plt.title("Feng plasma input function")
    plt.grid(True, alpha=0.3)
    savefig("01_feng_input.png")


def plot_tissue_params() -> None:
    t, cp = fine_grid()
    cases = [
        ("mean (K1=0.81, k2=0.38, k3=0.10)", 0.81, 0.38, 0.10),
        ("high uptake (K1=1.2, k2=0.3, k3=0.2)", 1.2, 0.3, 0.2),
        ("low uptake (K1=0.4, k2=0.5, k3=0.05)", 0.4, 0.5, 0.05),
        ("k3=0 (no trapping)", 0.81, 0.38, 0.0),
    ]
    plt.figure(figsize=(8, 5))
    for label, a, b, c in cases:
        ct = tissue_tac(t, cp, a, b, c)
        plt.plot(t, ct, lw=2, label=f"{label}; Ki={ki_true(a, b, c):.3f}")
    plt.xlabel("Time [min]")
    plt.ylabel("CT [µCi/mL]")
    plt.title("Noise-free tissue TACs (2TCM, k4=0)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    savefig("01_tissue_tacs.png")


def plot_noise_example() -> None:
    t, cp = fine_grid()
    ct = tissue_tac(t, cp, K1, K2, K3)
    starts, ends = frame_schedule()
    t_mid = frame_midpoints(starts, ends)
    frames = frame_average(t, ct, starts, ends)
    noisy = add_noise(frames, starts, ends, sc=1.0, rng=np.random.default_rng(7))

    plt.figure(figsize=(8, 5))
    plt.plot(t, ct, color="#888888", lw=1, label="fine-grid CT")
    plt.plot(t_mid, frames, "o-", color="#1f4e79", label="frame-averaged (noise-free)")
    plt.plot(t_mid, noisy, "s--", color="#b85c38", label="noisy frames (Sc=1.0)")
    plt.xlabel("Time [min]")
    plt.ylabel("Activity [µCi/mL]")
    plt.title("Frame averaging and Wu–Carson noise")
    plt.legend()
    plt.grid(True, alpha=0.3)
    savefig("01_noisy_vs_clean.png")


def plot_patlak_example() -> None:
    t, cp = fine_grid()
    ct = tissue_tac(t, cp, K1, K2, K3)
    starts, ends = frame_schedule()
    t_mid = frame_midpoints(starts, ends)
    frames = frame_average(t, ct, starts, ends)
    x, y = patlak_xy(t_mid, frames, t, cp)
    t_star = 20.0
    mask = t_mid >= t_star
    ki_hat, v0 = patlak(t_mid, frames, t, cp, t_star=t_star)
    x_line = np.linspace(x[mask].min(), x[mask].max(), 50)
    y_line = ki_hat * x_line + v0

    plt.figure(figsize=(6, 5))
    plt.plot(x[~mask], y[~mask], "o", color="#aaaaaa", label=f"t < {t_star:.0f} min")
    plt.plot(x[mask], y[mask], "o", color="#1f4e79", label=f"t ≥ {t_star:.0f} min")
    plt.plot(x_line, y_line, "-", color="#b85c38", lw=2, label=f"fit: Ki={ki_hat:.4f}")
    plt.xlabel(r"$\int_0^t C_p(\tau)\,d\tau \;/\; C_p(t)$ [min]")
    plt.ylabel(r"$C_T(t) / C_p(t)$")
    plt.title(f"Patlak plot (true Ki={ki_true(K1, K2, K3):.4f})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    savefig("02_patlak_plot.png")


def run_bias_variance_experiment() -> pd.DataFrame:
    t, cp = fine_grid()
    ct = tissue_tac(t, cp, K1, K2, K3)
    starts, ends = frame_schedule()
    t_mid = frame_midpoints(starts, ends)
    frames = frame_average(t, ct, starts, ends)
    ki = ki_true(K1, K2, K3)
    rng = np.random.default_rng(123)

    rows = []
    for sc in SC_LEVELS:
        for t_star in T_STARS:
            estimates = np.empty(N_REALIZATIONS)
            for i in range(N_REALIZATIONS):
                noisy = (
                    frames
                    if sc == 0.0
                    else add_noise(frames, starts, ends, sc=sc, rng=rng)
                )
                ki_hat, _ = patlak(t_mid, noisy, t, cp, t_star=t_star)
                estimates[i] = ki_hat
            bias = float(np.mean((estimates - ki) / ki))
            sd_pct = float(100.0 * np.std(estimates) / ki)
            rmse = float(np.sqrt(np.mean((estimates - ki) ** 2)))
            rows.append(
                {
                    "sc": sc,
                    "t_star": t_star,
                    "ki_true": ki,
                    "ki_mean": float(np.mean(estimates)),
                    "bias_rel": bias,
                    "sd_pct": sd_pct,
                    "rmse": rmse,
                    "n": N_REALIZATIONS,
                }
            )
            print(f"Sc={sc:.1f}, t*={t_star:.0f}: bias={bias:.4f}, SD%={sd_pct:.2f}")

    df = pd.DataFrame(rows)
    csv_path = RESULTS / "patlak_bias_variance.csv"
    df.to_csv(csv_path, index=False)
    print(f"wrote {csv_path}")
    return df


def plot_bias_variance(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for t_star, sub in df.groupby("t_star"):
        sub = sub.sort_values("sc")
        axes[0].plot(sub["sc"], 100 * sub["bias_rel"], "o-", label=f"t*={t_star:.0f}")
        axes[1].plot(sub["sc"], sub["sd_pct"], "o-", label=f"t*={t_star:.0f}")

    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xlabel("Noise scale Sc")
    axes[0].set_ylabel("Relative bias [%]")
    axes[0].set_title("Patlak bias vs noise")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_xlabel("Noise scale Sc")
    axes[1].set_ylabel("SD of Ki / Ki_true [%]")
    axes[1].set_title("Patlak variability vs noise")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(f"Patlak Monte Carlo (n={N_REALIZATIONS}, mean kinetics)")
    savefig("02_patlak_bias_variance.png")


def main() -> None:
    plot_feng()
    plot_tissue_params()
    plot_noise_example()
    plot_patlak_example()
    df = run_bias_variance_experiment()
    plot_bias_variance(df)


if __name__ == "__main__":
    main()
