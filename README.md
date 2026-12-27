# Patlak vs. Neural Network

Simulation and Patlak analysis of FDG time–activity curves (TACs): generate irreversible 2TCM kinetics from a Feng plasma input, add frame noise, and estimate the net uptake rate \(K_i\) by Patlak regression.

## What is implemented

- Feng plasma input function \(C_p(t)\)
- Irreversible two-tissue compartment model (`k4 = 0`) via convolution on a fine time grid
- Ground-truth \(K_i = K_1 k_3 / (k_2 + k_3)\)
- 26-frame PET schedule (8×15 s, 8×60 s, 10×300 s) with frame averaging
- Wu–Carson noise on frame values
- Patlak graphical analysis (fine-grid \(\int C_p\), linear fit for \(t \ge t^*\))
- Monte Carlo evaluation of Patlak bias and variance vs noise scale \(S_c\) and \(t^*\)
- Simulated training dataset (100,000 noisy TACs with known \(K_i\), 80/10/10 split)
- Unit tests for all steps, notebooks for the simulation and Patlak steps

## Results

Monte Carlo Patlak on mean kinetics (\(K_1=0.81\), \(k_2=0.38\), \(k_3=0.10\), \(K_i \approx 0.169\,\mathrm{min}^{-1}\)), \(n=1000\) realizations per setting:

| Finding | Detail |
|---|---|
| Noise-free accuracy | Relative bias \(\lesssim 0.6\%\) for \(t^* \in \{10,20,30\}\) min |
| Noise scale | SD of \(\hat K_i\) grows with Wu–Carson scale \(S_c\) |
| Choice of \(t^*\) | Later \(t^*\) → slightly lower bias, higher variance (fewer points) |

![Patlak bias and variance vs noise](results/02_patlak_bias_variance.png)

Table: [`results/patlak_bias_variance.csv`](results/patlak_bias_variance.csv)

## Repository layout

```text
patlak-vs-nn/
├── notebooks/
│   ├── 01_simulation.ipynb   # Feng input, 2TCM, frames, noise
│   ├── 02_patlak.ipynb       # Patlak derivation and experiments
│   └── 03_nn.ipynb           # placeholder
├── src/
│   ├── input_function.py
│   ├── compartment.py
│   ├── frames.py
│   ├── noise.py
│   ├── patlak.py
│   ├── dataset.py            # dataset simulation, split, normalization
│   └── models.py             # placeholder
├── scripts/
│   ├── generate_dataset.py   # write data/sim_100k.npz (not in Git)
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
jupyter notebook notebooks/
```

## Limitations

- Simulation only; no measured plasma input from real scans
- Fixed Feng input function
- Noise applied to frame values, not full PET reconstruction noise
- Irreversible assumption (`k4 = 0`)

## References

- Karakatsanis et al., *Phys Med Biol* 2013 — dynamic whole-body PET parametric imaging
- Karakatsanis et al., *Phys Med Biol* 2015 — generalized whole-body Patlak
- Feng et al. 1993 / EJNMMI Physics 2024 — input parameters & 26-frame schedule
- Wu & Carson 2002 — noise model (via Relative Patlak literature)
