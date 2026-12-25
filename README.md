# Combinatorial Spectrum Auctions & Differentiable Mechanism Design (`combinatorial-spectrum-auction-marl`)

[![CI](https://github.com/nvttlearncode/combinatorial-spectrum-auction-marl/actions/workflows/ci.yml/badge.svg)](https://github.com/nvttlearncode/combinatorial-spectrum-auction-marl/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Differentiable%20Mechanism%20Design-EE4C2C?logo=pytorch&logoColor=white)
![SciPy HiGHS](https://img.shields.io/badge/Solver-SciPy%20HiGHS%20MILP%20%2B%20Exact%20B%26B-059669)

A flagship computational economics & algorithmic mechanism design laboratory rigorously benchmarking **classical analytical mechanisms**, **exact core-selecting cutting-plane optimization**, **real-world Combinatorial Clock Auctions (CCA)**, and **differentiable deep mechanism design (PyTorch RegretNet)** against **strategic Multi-Agent Reinforcement Learning (MARL) bidders** and **false-name shill-bidding attacks**.

---

## Key Scientific Highlights (Real 5-Seed Experimental Results)

All benchmarks are evaluated across **5 independent seeds** (`42, 101, 202, 303, 404`) and **3 canonical spectrum market structures** ($200$ paired held-out auction instances per scenario, $600$ total) with 95% Student-$t$ and bootstrap confidence intervals:

| Scenario | Mechanism | Seller Revenue (Mean ± 95% CI) | Allocative Efficiency (%) | Core Violation | Empirical Ex-Post Regret |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Local-Global Synergy** | **VCG (Clarke Pivot)** | `10.692 ± 0.388` | `100.00%` | `0.875 ± 0.149` | `0.0000` |
| **Local-Global Synergy** | **Core-Selecting (Nearest-VCG)** | **`11.567 ± 0.256`** (+8.2%, $p < 10^{-16}$) | `100.00%` | **`0.000000`** | `0.1821 ± 0.0622` |
| **Local-Global Synergy** | **CCA (Clock + Core)** | `11.552 ± 0.259` | `100.00%` | **`0.000000`** | `0.1820 ± 0.0635` |
| **Local-Global Synergy** | **RegretNet (PyTorch)** | `11.365 ± 0.329` (+6.3% vs VCG) | `95.95% ± 0.71%` | `0.827 ± 0.221` | `0.5211 ± 0.1419` |
| **Symmetric Complementary** | **VCG / Core-Selecting** | `12.640 ± 0.222` | `100.00%` | `0.000000` | `0.0000` |
| **Symmetric Complementary** | **CCA (Clock + Core)** | `12.529 ± 0.242` | `99.97% ± 0.06%` | `0.000000` | `0.0144 ± 0.0221` |
| **Symmetric Complementary** | **RegretNet (PyTorch)** | **`13.115 ± 0.246`** (+3.8%, $p < 10^{-16}$) | `99.18% ± 0.17%` | `0.144 ± 0.060` | `0.2653 ± 0.0670` |
| **Asymmetric Budget-Cap** | **VCG / Core-Selecting** | `11.178 ± 0.149` | `100.00%` | `0.000000` | `0.0000` |
| **Asymmetric Budget-Cap** | **CCA (Clock + Core)** | `11.015 ± 0.180` | `99.98% ± 0.04%` | `0.000000` | `0.0084 ± 0.0113` |
| **Asymmetric Budget-Cap** | **RegretNet (PyTorch)** | **`11.488 ± 0.187`** (+2.8%, $p < 10^{-14}$) | `98.80% ± 1.11%` | `0.179 ± 0.136` | `0.2845 ± 0.0513` |

### Core Takeaways
1. **VCG Core Collapse & Exact Cutting-Plane Restoration:** On *Local-Global Synergy* markets, VCG fails the Core with mean blocking coalition gap `0.875` (and up to `1.157` at intermediate synergy $\gamma = 0.8$). Our exact Day–Cramton Cutting-Plane Row Generation algorithm eliminates blocking violations to `0.000000` (`max <= 3.6e-15`) in `< 1` average iteration while lifting revenue by **+8.2%** (`+17.7%` at $\gamma=0.4$) at **100.0% allocative efficiency**.
2. **Shill-Bidding Vulnerability Annihilated:** False-name splitting attacks succeed on **84.0%–100.0%** of VCG auctions (`+1.74` to `+3.69` attacker gain). **Core-Selecting reduces shill gain to `0.0000 ± 0.0000` (0.0% attack success rate across 450/450 audited instances)**.
3. **Differentiable Mechanism Design Breaks the VCG/Core Ceiling — With Honest Trade-offs:** When VCG already lies inside the Core (*Symmetric Complementary* and *Asymmetric Budget-Cap*), Core-Selecting cannot improve revenue over VCG. Our structurally feasible, exact-IR (`IR violation = 0.0`) **Equivariant Combinatorial RegretNet** surpasses both VCG and Core-Selecting on revenue (**+2.8% to +3.8%**, $p < 10^{-14}$) by trading 0.8%–4.0% allocative efficiency and introducing a controlled $\varepsilon$-IC ex-post regret gap tunable via the Augmented Lagrangian penalty $\rho_0$.
4. **Emergent Game-Theoretic Equilibrium Under MARL Bidders:** Independent **PPO** strategic bidders dynamically rediscover the **Day–Milgrom equilibrium shading effect** — local winners learn to shade bids to $\alpha_{\text{local}} = 0.863$ under Core-Selecting (vs. $0.927$ under VCG), yet Core-Selecting still outperforms VCG on strategic equilibrium revenue (`10.733` vs. `10.395` under PPO; `9.475` vs. `8.541` under EXP3).

---

## Visual Summary

| Multi-Seed Mechanism Comparison | Cutting-Plane Convergence & Shill-Bidding Audit |
| :---: | :---: |
| ![Mechanism Comparison](reports/figures/fig1_mechanism_comparison.png) | ![Cutting-Plane and Shill](reports/figures/fig2_cutting_plane_and_shill.png) |

| RegretNet Augmented Lagrangian & MARL PPO Dynamics | Exact Solver Scalability & Synergy Stress Test |
| :---: | :---: |
| ![RegretNet and MARL](reports/figures/fig3_regretnet_and_marl.png) | ![Scalability Stress Test](reports/figures/fig4_scalability_stress_test.png) |

> **Interactive Dashboard:** Open [`dashboard/index.html`](dashboard/index.html) directly in any browser (106 KB single-file Plotly CDN dashboard) to explore scenario filters, cutting-plane traces, RegretNet training dynamics, MARL trajectories, and stress tests interactively.
> **Full Scientific Manuscript:** See [`PAPER.md`](PAPER.md) for complete formal definitions, theorems, proofs, statistical tests, and honest limitations.

---

## Repository Architecture

```text
combinatorial-spectrum-auction-marl/
├── src/
│   ├── env/
│   │   └── spectrum_market.py      # 3 economic spectrum scenarios (spatial grid synergy, local-global, budget caps)
│   ├── mechanisms/
│   │   ├── wdp.py                  # Exact WDP: SciPy HiGHS MILP + custom bitmask Exact Branch-and-Bound
│   │   ├── vcg.py                  # Exact VCG Clarke-pivot payments + Day-Raghavan separation MILP
│   │   ├── core_selecting.py       # Day-Cramton Quadratic Core-Selecting via Cutting-Plane Row Generation
│   │   └── cca.py                  # 3-stage Combinatorial Clock Auction (Clock + GARP Supplementary + Core)
│   ├── neural/
│   │   ├── regretnet.py            # Equivariant Combinatorial RegretNet (exact polytope feasibility & IR >= 0)
│   │   └── trainer.py              # Vectorized multi-restart PGD regret estimator & Augmented Lagrangian trainer
│   ├── bidders/
│   │   ├── strategies.py           # Ex-post regret (IC) audit & false-name shill-bidding attack simulator
│   │   └── marl.py                 # Independent PPO & No-Regret EXP3 strategic MARL bidders
│   └── utils/
│       └── stats.py                # Student-t & bootstrap 95% CIs, paired t-test & Wilcoxon signed-rank
├── experiments/
│   ├── run_all.py                  # Full reproducible 5-seed experiment suite
│   └── generate_visuals.py         # Generates 4 publication-grade 300-DPI PNGs & Plotly dashboard
├── tests/
│   ├── test_mechanisms.py          # Exact WDP, VCG DSIC/IR, Core-Selecting, Shill-Bidding & CCA theorem tests
│   └── test_neural_and_marl.py     # RegretNet polytope feasibility, structural IR, equivariance & MARL tests
├── reports/
│   ├── benchmark_results.json      # Complete machine-readable experimental outputs
│   ├── *.csv                       # Summary, statistical tests, shill, ablation, MARL & stress-test tables
│   └── figures/*.png               # 4 publication-grade PNG figures
├── dashboard/
│   └── index.html                  # Standalone Plotly CDN interactive dashboard (< 300 KB)
├── PAPER.md                        # Full technical research paper
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml        # Automated GitHub Actions CI verification
```

---

## Quickstart & Reproducibility

```bash
# 1. Install dependencies (CPU PyTorch + SciPy HiGHS + Matplotlib + Pytest)
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt

# 2. Run the full mathematical invariant test suite (19 tests)
pytest -v

# 3. Reproduce all 5-seed experiments (benchmark, shill audit, ablation, MARL, stress tests)
python -m experiments.run_all

# 4. Regenerate all 4 PNG figures and the interactive HTML dashboard
python -m experiments.generate_visuals
```

### Docker
```bash
docker build -t spectrum-auction-marl .
docker run --rm spectrum-auction-marl
```
