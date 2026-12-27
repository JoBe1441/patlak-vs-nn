# Patlak vs. Neural Network

Simulation and Patlak analysis of FDG time–activity curves (TACs): generate irreversible 2TCM kinetics from a Feng plasma input, add frame noise, and estimate the net uptake rate \(K_i\) by Patlak regression and with small neural networks.

## What is implemented

- Feng plasma input function \(C_p(t)\)
- Irreversible two-tissue compartment model (`k4 = 0`) via convolution on a fine time grid
- Ground-truth \(K_i = K_1 k_3 / (k_2 + k_3)\)
- 26-frame PET schedule (8×15 s, 8×60 s, 10×300 s) with frame averaging
- Wu–Carson noise on frame values
- Patlak graphical analysis (fine-grid \(\int C_p\), linear fit for \(t \ge t^*\))
- Monte Carlo evaluation of Patlak bias and variance vs noise scale \(S_c\) and \(t^*\)
- Simulated training dataset (100,000 noisy TACs with known \(K_i\), 80/10/10 split)
- MLP and 1D-CNN (PyTorch) that predict \(K_i\) directly from the 26 noisy frame values
- Nonlinear 2TCM fit as an independent check of the \(K_i\) estimates
- Comparison of all methods on the same test curves, and under distribution shift
- Unit tests and notebooks for all steps

## Results

### Patlak: bias and variance

Monte Carlo Patlak on mean kinetics (\(K_1=0.81\), \(k_2=0.38\), \(k_3=0.10\), \(K_i \approx 0.169\,\mathrm{min}^{-1}\)), \(n=1000\) realizations per setting:

| Finding | Detail |
|---|---|
| Noise-free accuracy | Relative bias \(\lesssim 0.6\%\) for \(t^* \in \{10,20,30\}\) min |
| Noise scale | SD of \(\hat K_i\) grows with Wu–Carson scale \(S_c\) |
| Choice of \(t^*\) | Later \(t^*\) → slightly lower bias, higher variance (fewer points) |

![Patlak bias and variance vs noise](results/02_patlak_bias_variance.png)

Table: [`results/patlak_bias_variance.csv`](results/patlak_bias_variance.csv)

### Neural networks vs. Patlak

RMSE of \(K_i\) in \(\mathrm{min}^{-1}\) on 10,000 held-out test curves with randomly drawn kinetics (mean \(K_i \approx 0.187\,\mathrm{min}^{-1}\)):

| \(S_c\) | Patlak \(t^*=10\) | Patlak \(t^*=20\) | MLP | 1D-CNN | 2TCM fit |
|---|---|---|---|---|---|
| 0.1 | 0.0021 | 0.0016 | 0.0010 | 0.0016 | 0.0004 |
| 0.3 | 0.0025 | 0.0030 | 0.0015 | 0.0016 | 0.0019 |
| 1.0 | 0.0065 | 0.0094 | 0.0045 | 0.0046 | 0.0187 |

| Finding | Detail |
|---|---|
| High noise (\(S_c=1.0\)) | MLP RMSE is 32% lower than Patlak with \(t^*=10\) and 53% lower than with \(t^*=20\) min |
| Bias | Networks within \(\pm 0.1\%\) of mean \(K_i\); Patlak \(-0.3\) to \(-0.7\%\) |
| MLP vs. 1D-CNN | Similar at \(S_c \ge 0.3\); the convolutional layers give no advantage here |
| Choice of \(t^*\) | \(t^*=20\) is better at \(S_c=0.1\), \(t^*=10\) at \(S_c \ge 0.3\) (more points in the fit) |
| 2TCM fit | Most accurate at \(S_c=0.1\), which confirms the simulated \(K_i\) values independently of Patlak |
| 2TCM fit at \(S_c=1.0\) | Median error equals the MLP (0.0025), but 12 of 3,411 curves are far off and dominate the RMSE: \(k_2\) and \(k_3\) cannot be separated reliably there |

![RMSE and bias vs noise](results/03_rmse_bias_vs_noise.png)

![True vs estimated Ki](results/03_scatter.png)

Table: [`results/metrics.csv`](results/metrics.csv)

### Distribution shift

The networks were also tested on data they were not trained for. Patlak receives the actual input function in every case; the networks only see the TAC.

| Finding | Detail |
|---|---|
| Input amplitude +10% | Networks overestimate \(K_i\) by 10%; Patlak bias stays below 1% |
| Slower plasma clearance (\(\lambda_3 \times 0.7\)) | Networks overestimate \(K_i\) by about 8%; Patlak bias stays below 1% |
| Different tissue (\(k_3 \times 0.3\) or \(\times 2\)) | MLP still has the lowest RMSE; the CNN loses its advantage at low \(k_3\) |

The networks outperform Patlak only as long as the input function matches the training data. They have learned the fixed Feng input implicitly, so a change in \(C_p\) is misread as a change in \(K_i\).

![Distribution shift](results/03_distribution_shift.png)

Table: [`results/distribution_shift.csv`](results/distribution_shift.csv)

## Repository layout

```text
patlak-vs-nn/
├── notebooks/
│   ├── 01_simulation.ipynb   # Feng input, 2TCM, frames, noise
│   ├── 02_patlak.ipynb       # Patlak derivation and experiments
│   └── 03_nn.ipynb           # networks vs. Patlak
├── src/
│   ├── input_function.py
│   ├── compartment.py
│   ├── frames.py
│   ├── noise.py
│   ├── patlak.py
│   ├── dataset.py            # dataset simulation, split, normalization
│   ├── models.py             # MLP, 1D-CNN, training
│   └── fit_2tcm.py           # nonlinear 2TCM fit
├── scripts/
│   ├── generate_dataset.py   # write data/sim_100k.npz (not in Git)
│   ├── train_models.py       # write checkpoints/ (not in Git)
│   ├── compare_methods.py    # metrics, distribution shift, plots
│   └── generate_results.py   # regenerate plots and CSV
├── tests/
├── results/
├── requirements.txt
└── README.md
```

## Methods

| Piece | Implementation |
|---|---|
| Input | Feng et al. 1993 parameters (as in EJNMMI Physics 2024) |
| Tissue | Irreversible 2TCM via convolution on \(\Delta t = 0.01\) min grid |
| Frames | 8×15 s + 8×60 s + 10×300 s (26 frames, 60 min) |
| Noise | \(SD_m = S_c \sqrt{c_m e^{\lambda t_m}/\Delta t_m}\) (Wu & Carson 2002) |
| Patlak | Fine-grid \(\int C_p\), interpolate to frame mid-times, linear fit for \(t \ge t^*\) |
| Dataset | 100,000 TACs; \(K_1, k_2, k_3\) normal around 0.81 / 0.38 / 0.10 with 40% SD, \(S_c \in \{0.1, 0.3, 1.0\}\) |
| Networks | Adam, MSE on standardized \(K_i\), early stopping on validation loss; scaling from training data only |
| 2TCM fit | `scipy.optimize.curve_fit` for \(K_1, k_2, k_3\), weighted with the noise model |
| Metrics | RMSE in \(\mathrm{min}^{-1}\); bias = mean error in % of mean true \(K_i\) |

## Setup

```bash
git clone https://github.com/JoBe1441/patlak-vs-nn.git
cd patlak-vs-nn

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Reproduce

```bash
pytest
python scripts/generate_results.py
python scripts/generate_dataset.py
python scripts/train_models.py
python scripts/compare_methods.py
jupyter notebook notebooks/
```

## Limitations

- Simulation only; no measured plasma input from real scans
- Fixed Feng input function; the networks do not generalize to other inputs
- Networks are trained and tested on the same simulated parameter and noise model, which favors them over Patlak
- One training run per network; small differences between MLP and CNN are not meaningful
- Noise applied to frame values, not full PET reconstruction noise
- Irreversible assumption (`k4 = 0`)

## References

- Karakatsanis et al., *Phys Med Biol* 2013 — dynamic whole-body PET parametric imaging
- Karakatsanis et al., *Phys Med Biol* 2015 — generalized whole-body Patlak
- Feng et al. 1993 / EJNMMI Physics 2024 — input parameters & 26-frame schedule
- Wu & Carson 2002 — noise model (via Relative Patlak literature)
