# Patlak vs. Neural Network

Reproducible comparison of **Patlak graphical analysis** and a **neural network** for estimating the FDG net uptake rate constant (\(K_i\)) from noisy time–activity curves (TACs).

**Status:** Weeks 1–2 complete (simulation + Patlak). Week 3 (neural net) is next.

## Motivation

In FDG PET, the net influx rate \(K_i\) quantifies irreversible tracer uptake and is widely used as a surrogate for tissue glucose metabolism. The classical approach fits a Patlak plot to late-time TAC samples given a plasma input function. That estimate is sensitive to noise, frame timing, and how well the irreversible-uptake assumption holds.

This project asks a practical question:

> Can a neural network learn to predict \(K_i\) directly from noisy TACs, and how does that compare to Patlak regression across noise levels?

The setup follows the whole-body Patlak / parametric PET line of work (Karakatsanis et al., *Phys Med Biol* 2013 & 2015) and is intended as a public, reproducible RISE portfolio project.

## Pipeline

1. **Simulate** FDG TACs with a Feng plasma input and an irreversible two-tissue compartment model (`k4 = 0`).
2. **Estimate \(K_i\)** with Patlak linear regression (classical baseline) — **done**.
3. **Train a neural network** to map noisy TAC frames → \(K_i\) — *in progress*.
4. **Compare** both methods (bias, variance / RMSE) as a function of noise level.

Ground-truth \(K_i = K_1 k_3 / (k_2 + k_3)\) comes from the simulated kinetics.

## Key results so far (Week 2)

Monte Carlo Patlak on mean Relative-Patlak kinetics (\(K_1=0.81\), \(k_2=0.38\), \(k_3=0.10\), \(K_i \approx 0.169\,\mathrm{min}^{-1}\)), \(n=1000\) noise realizations per setting:

| Finding | Detail |
|---|---|
| Noise-free accuracy | Relative bias \(\lesssim 0.6\%\) for \(t^\* \in \{10,20,30\}\) min |
| Noise scale | SD of \(\hat K_i\) grows with Wu–Carson scale \(S_c\) |
| Choice of \(t^\*\) | Later \(t^\*\) → slightly lower bias, higher variance (fewer points) |

![Patlak bias and variance vs noise](results/02_patlak_bias_variance.png)

Full table: [`results/patlak_bias_variance.csv`](results/patlak_bias_variance.csv).

## Repository layout

```text
patlak-vs-nn/
├── notebooks/
│   ├── 01_simulation.ipynb   # Week 1: Feng, 2TCM, frames, noise
│   ├── 02_patlak.ipynb       # Week 2: Patlak derivation + experiments
│   └── 03_nn.ipynb           # Week 3: neural net (todo)
├── src/
│   ├── input_function.py     # Feng plasma input
│   ├── compartment.py        # 2TCM convolution + ki_true
│   ├── frames.py             # 26-frame schedule + averaging
│   ├── noise.py              # Wu & Carson (2002) noise
│   ├── patlak.py             # Patlak regression
│   ├── dataset.py            # (Week 3)
│   └── models.py             # (Week 3)
├── scripts/
│   └── run_week1_week2.py    # Regenerate plots + bias/variance CSV
├── tests/
├── results/                  # Figures and tables
├── requirements.txt
└── README.md
```

## Methods (brief)

| Piece | Implementation |
|---|---|
| Input | Feng et al. 1993 parameters (as in EJNMMI Physics 2024) |
| Tissue | Irreversible 2TCM via convolution on \(\Delta t = 0.01\) min grid |
| Frames | 8×15 s + 8×60 s + 10×300 s (26 frames, 60 min) |
| Noise | \(SD_m = S_c \sqrt{c_m e^{\lambda t_m}/\Delta t_m}\) (Wu & Carson 2002) |
| Patlak | Fine-grid \(\int C_p\), interpolate to frame mid-times, linear fit for \(t \ge t^\*\) |
| Neural net | MLP / 1D-CNN — Week 3 |

## Setup

```bash
git clone https://github.com/JoBe1441/patlak-vs-nn.git
cd patlak-vs-nn

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Reproduce Week 1–2

```bash
pytest
python scripts/run_week1_week2.py   # writes figures + CSV into results/
jupyter notebook notebooks/
```

1. `01_simulation.ipynb` — Feng input, tissue TACs, frames, noise  
2. `02_patlak.ipynb` — Patlak derivation, single-curve fit, bias/variance sweep  
3. `03_nn.ipynb` — neural net comparison (upcoming)

## Limitations

- Simulation only; no measured plasma input from real scans  
- Fixed Feng input (the network in Week 3 will otherwise overfit that shape)  
- Noise is applied to frame values, not full PET reconstruction noise  
- Irreversible assumption (`k4 = 0`); generalized Patlak is out of scope for Weeks 1–2

## References

- Karakatsanis et al., *Phys Med Biol* 2013 — dynamic whole-body PET parametric imaging  
- Karakatsanis et al., *Phys Med Biol* 2015 — generalized whole-body Patlak  
- Feng et al. 1993 / EJNMMI Physics 2024 — input parameters & 26-frame schedule  
- Wu & Carson 2002 — noise model (via Relative Patlak literature)

## Suggested GitHub “About” description

> Reproducible pipeline comparing Patlak regression and a neural network for estimating FDG net uptake rate (Ki) from noisy simulated time-activity curves.

**Suggested topics:** `pet` · `fdg` · `patlak` · `pharmacokinetics` · `neural-networks` · `medical-imaging`
