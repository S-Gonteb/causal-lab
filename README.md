# Causal Lab

[![Streamlit App](https://img.shields.io/badge/Live_App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://causal-lab-sg.streamlit.app)
[![CI](https://github.com/S-Gonteb/causal-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/S-Gonteb/causal-lab/actions/workflows/ci.yml)

**Causal Lab** is an interactive experimentation and causal inference workbench for product data scientists and ML engineers. Explore core A/B testing pitfalls, variance reduction, and heterogeneous treatment effect (CATE) modeling directly in the **[live Streamlit app](https://causal-lab-sg.streamlit.app)**.

## Modules

| Module | Experimentation Problem | Statistical Method | Interactive Output |
| :--- | :--- | :--- | :--- |
| **Peeking Lab** | Repeated significance checking inflates Type I error (false alarms) under a true null | Vectorized Monte Carlo A/A simulation & Lan-DeMets O'Brien-Fleming alpha spending | Cumulative FPR by peek vs. target $\alpha$ and 15 live simulated $p$-value paths |
| **Power & Sample Size** | Underpowered tests miss real lifts; small MDEs trigger $1 / \text{MDE}^2$ sample explosions | Two-proportion $z$-test power function with binary-search sample size solver | Power curves across 0.5x/1x/1.5x MDE, runtime estimates, and $1 / \text{MDE}^2$ tradeoff curve |
| **CUPED Lab** | High outcome variance demands long runtimes and large traffic allocations | Pre-experiment covariate adjustment ($\theta = \text{Cov}(Y, X) / \text{Var}(X)$) with Welch's $t$-test | Standard A/B vs. CUPED confidence intervals, effective sample multiplier, and empirical vs. $\rho^2$ reduction |
| **Uplift Lab** | Targeting high-propensity users wastes budget on Sure Things or triggers Sleeping Dogs | T-Learner & X-Learner (`HistGradientBoosting`) benchmarked against a conversion baseline | Held-out Qini curves with Top-$K\%$ budget targeting, observed decile uplift, and segment-level CATE |

## Engineering & Statistical Rigor

- **Decoupled Architecture:** Pure `numpy`, `scipy`, and `scikit-learn` statistical engine in [`src/causal_lab/`](src/causal_lab/) separated cleanly from Streamlit/Plotly presentation layers in [`views/`](views/).
- **Vectorized Simulation & Leakage-Free Evaluation:** Vectorized Monte Carlo A/A test simulation for sub-second interactivity and stratified 70/30 `(treatment, outcome)` held-out splits for unbiased uplift scoring.
- **Real-World Data + Synthetic Ground Truth:** Evaluates both the 64k-row randomized **Hillstrom MineThatData** email campaign (`data/hillstrom.csv.gz`) and a ground-truth synthetic generator covering four personas (*Persuadables*, *Sure Things*, *Lost Causes*, *Sleeping Dogs*), with explicit diagnostics when real-world CATE heterogeneity is flat.
- **Automated Verification (`pytest` + GitHub Actions):** Test suite asserts theoretical statistical bounds—FPR control under fixed, naive peeking, and O'Brien-Fleming sequential testing; $\rho^2$ CUPED variance reduction and unbiased ATE; monotonic power curves; Qini ranking and true-CATE correlation; and Pandas 3 PyArrow string dtype compatibility.

## Project Structure

```text
causal-lab/
├── .github/workflows/
│   └── ci.yml                  # GitHub Actions CI (Python 3.12, pytest)
├── app.py                      # Streamlit entrypoint and multipage navigation
├── data/
│   └── hillstrom.csv.gz        # Compressed 64k Hillstrom MineThatData RCT dataset
├── requirements.txt            # Runtime and test dependencies
├── src/causal_lab/
│   ├── peeking.py              # Monte Carlo peeking & O'Brien-Fleming alpha spending
│   ├── power.py                # Two-proportion power curves & sample size solver
│   ├── cuped.py                # CUPED covariate adjustment & Welch inference
│   ├── uplift.py               # T-Learner, X-Learner, Qini curves, decile & segment CATE
│   └── data.py                 # Hillstrom loader & synthetic 4-persona generator
├── tests/
│   ├── test_peeking.py         # FPR inflation and sequential control bounds
│   ├── test_power_cuped.py     # Power monotonicity, exact solver, and ρ² reduction
│   └── test_uplift.py          # Qini ranking, CATE recovery, and Pandas string dtypes
└── views/
    ├── peeking_page.py         # Peeking Lab UI
    ├── power_page.py           # Power & Sample Size UI
    ├── cuped_page.py           # CUPED Lab UI
    └── uplift_page.py          # Uplift Lab UI
```

## Run Locally

```bash
pip install -r requirements.txt
pytest -v
streamlit run app.py
```
