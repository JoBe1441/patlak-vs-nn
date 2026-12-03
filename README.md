# Patlak vs. Neural Network

Reproducible comparison of **Patlak graphical analysis** and a **neural network** for estimating the FDG net uptake rate constant (\(K_i\)) from noisy time–activity curves (TACs).

## Motivation

In FDG PET, the net influx rate \(K_i\) quantifies irreversible tracer uptake and is widely used as a surrogate for tissue glucose metabolism. The classical approach fits a Patlak plot to late-time TAC samples given a plasma input function. That estimate is sensitive to noise, frame timing, and how well the irreversible-uptake assumption holds.

This project asks a practical question:

> Can a neural network learn to predict \(K_i\) directly from noisy TACs, and how does that compare to Patlak regression across noise levels?

## What this repository does

The intended pipeline is:

1. **Simulate** FDG TACs with a standard two-tissue compartment model and a plasma input function.
2. **Estimate \(K_i\)** with Patlak linear regression (classical baseline).
3. **Train a neural network** to map noisy TAC frames → \(K_i\).
4. **Compare** both methods (bias, variance / RMSE, robustness) as a function of noise level.

Ground-truth \(K_i\) comes from the simulated kinetic parameters, so methods can be evaluated without clinical labels.

## Repository layout

```text
patlak-vs-nn/
├── notebooks/
│   ├── 01_simulation.ipynb   # TAC simulation & visualization
│   ├── 02_patlak.ipynb       # Patlak estimation experiments
│   └── 03_nn.ipynb           # Neural-net training & comparison
├── src/
│   ├── input_function.py     # Plasma / arterial input function
│   ├── compartment.py        # Two-tissue compartment model
│   ├── frames.py             # Frame timing / TAC sampling
│   ├── noise.py              # Noise models for simulated curves
│   ├── patlak.py             # Patlak regression
│   ├── dataset.py            # Dataset generation for ML
│   └── models.py             # Neural network definitions
├── tests/                    # Unit tests for core kinetics & Patlak
├── requirements.txt
└── README.md
```

## Methods (brief)

| Approach | Idea |
|---|---|
| **Patlak** | Linearize irreversible uptake for \(t > t^*\); slope ≈ \(K_i\) |
| **Neural net** | Supervised regression from (noisy) TAC vectors to \(K_i\) |

Both methods are evaluated on the same simulated cohorts so differences reflect estimator behavior rather than dataset mismatch.

## Setup

```bash
git clone https://github.com/JoBe1441/patlak-vs-nn.git
cd patlak-vs-nn

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

Explore the notebooks in order:

```bash
jupyter notebook notebooks/
```

1. `01_simulation.ipynb` — generate and inspect TACs  
2. `02_patlak.ipynb` — run Patlak fits and look at error vs. noise  
3. `03_nn.ipynb` — train the network and compare against Patlak  

Run unit tests:

```bash
pytest
```

## Dependencies

- **NumPy / SciPy** — simulation and numerical fitting  
- **PyTorch** — neural network training  
- **Matplotlib / Pandas** — analysis and plots  
- **Jupyter / pytest** — notebooks and tests  

See `requirements.txt` for the full list.

## Project status

Scaffold is in place (module layout, notebooks, tests, dependencies). Implementation of the simulation, Patlak, and neural-network pipelines is the next step.

## Suggested GitHub “About” description

> Reproducible pipeline comparing Patlak regression and a neural network for estimating FDG net uptake rate (Ki) from noisy simulated time-activity curves.

**Suggested topics:** `pet` · `fdg` · `patlak` · `pharmacokinetics` · `neural-networks` · `medical-imaging`

## License

No license file has been added yet. Add one if you intend the project to be reused or cited.
