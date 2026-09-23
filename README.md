# First-order Martingale Model Risk and Semi-static Hedging

Numerical replication of the paper **"First-order Martingale model risk and semi-static hedging"** — two self-contained experiments covering:

1. **Exp 1 — Forward-start European payoff** `g(μ) = E[(X₂−X₁)⁺]`
2. **Exp 2 — American put optimal stopping**

---

## Repository Structure

```
.
├── src/               # Core implementation modules
│   ├── models.py      # Sample generation (Black–Scholes, Bachelier)
│   ├── payoffs.py     # Payoff functions and pathwise derivatives
│   ├── sensitivities.py  # All first-order Wasserstein sensitivity formulas
│   ├── hedges.py      # Hedge function estimators (h, f)
│   ├── stopping.py    # Optimal stopping utilities for the American put
│   ├── transport.py   # Almost worst-case transport directions
│   ├── validation.py  # Numerical sanity checks
│   └── figures.py     # Plotting utilities
├── exp/
│   ├── exp_1_forward_start.py  # Experiment 1 runner
│   └── exp_2_american_put.py   # Experiment 2 runner
├── tests/             # pytest test suite (71 tests)
├── data/              # Data directory (synthetic; no files committed)
├── configs/           # Experiment configuration stubs
├── results/           # Output figures, CSVs, JSON checks, RESULTS.md
└── README.md
```

---

## Experiments

### Experiment 1 — Forward-start European Payoff

Implements and validates six first-order model-risk sensitivity notions:

| Notation | Description |
|----------|-------------|
| `S_std` | Unconstrained standard (p=2) Wasserstein |
| `S_ad` | Unconstrained adapted Wasserstein |
| `S_ad_m1` | Adapted + first-marginal constrained |
| `S_ad_M` | Adapted + martingale constrained |
| `S_ad_M_m1` | Adapted + martingale + first-marginal constrained |
| `S_std_M` | Classical standard-Wasserstein martingale constrained |

**Key validated findings**:
- `S_std > S_std_M > S_ad > S_ad_m1 > S_ad_M = S_ad_M_m1` for all σ
- BS sensitivities decrease with σ; Bachelier sensitivities are exactly constant
- Adapted martingale sensitivity is ~44% smaller than classical martingale sensitivity at σ=0.40
- Finite-radius slope estimates converge to theoretical first-order values

### Experiment 2 — American Put Optimal Stopping

Two-date American put solved via exact conditional pricing (Black–Scholes / Bachelier closed forms). Computes:
- Optimal stopping rule τ̂(x₁)
- Unconstrained adapted, first-marginal, martingale, and martingale+marginal adapted sensitivities
- Optimal hedge functions h(x₁) and f(x₁)
- Worst-case target distributions and small-r slope checks

---

## Installation

```bash
pip install numpy scipy pandas matplotlib seaborn pytest
```

---

## Running

```bash
# Experiment 1 (forward-start European payoff)
python exp/exp_1_forward_start.py

# Experiment 2 (American put)
python exp/exp_2_american_put.py

# Tests
pytest tests/ -q
```

All results are written to `results/`.

---

## Results Summary

See [`results/RESULTS.md`](results/RESULTS.md) for full numerical findings, validated hypotheses, and figure descriptions.
