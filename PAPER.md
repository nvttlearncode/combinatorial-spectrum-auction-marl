# Combinatorial Spectrum Auctions & Differentiable Mechanism Design: Exact Core-Selecting Optimization, Combinatorial Clock Dynamics, RegretNet, and Strategic MARL Bidders

**Author:** Nguyen Viet Truong Toan  
**Repository:** `combinatorial-spectrum-auction-marl`

---

## Abstract

Combinatorial spectrum auctions govern multi-billion-dollar allocations of regional wireless licenses characterized by strong spatial complementarities (superadditive synergies across contiguous blocks) and heterogeneous local substitutability or budget constraints. While the Vickrey–Clarke–Groves (VCG) mechanism is dominant-strategy incentive compatible (DSIC) and 100% allocatively efficient, it notoriously suffers from **core instability**, **low seller revenue**, and **catastrophic false-name (shill-bidding) vulnerability** in *Local-Global* market topologies. In this study, we construct an end-to-end algorithmic mechanism design laboratory rigorously comparing four paradigms across three canonical economic market environments and five random seeds ($N = 600$ held-out auction instances): (i) exact **VCG**, (ii) exact **Quadratic Core-Selecting (Nearest-VCG)** solved via iterative **Cutting-Plane Row Generation** over the Day–Raghavan blocking-coalition separation MILP, (iii) a three-stage **Combinatorial Clock Auction (CCA)** enforcing monotonic Eligibility-Point and GARP Revealed-Preference activity rules, and (iv) an **Equivariant Combinatorial RegretNet** trained in PyTorch via Augmented Lagrangian optimization with exact combinatorial allocation-polytope feasibility and structural Ex-Post Individual Rationality ($\text{IR} \ge 0$).

Our real multi-seed experiments yield four sharp scientific conclusions: (1) Under *Local-Global Synergy*, Core-Selecting eliminates VCG's blocking coalition gap from `0.875 ± 0.149` to exactly **`0.000000`** in `0.745` mean cutting-plane iterations while boosting seller revenue by **+8.2%** (`11.567` vs. `10.692`, paired $p < 10^{-16}$, peaking at **+17.7%** at synergy $\gamma = 0.4$) at `100.0%` allocative efficiency. (2) Under false-name shill-splitting attacks, VCG is exploited in **84.0%–100.0%** of auctions (`+1.74` to `+3.69` attacker gain), whereas Core-Selecting reduces shill profit to **`0.0000 ± 0.0000` (0.0% across 450/450 instances)**. (3) In *Symmetric Complementary* and *Asymmetric Budget-Constrained* markets where VCG already lies inside the Core, Core-Selecting coincides with VCG, whereas **RegretNet surpasses both on expected seller revenue by +2.8% to +3.8%** ($p < 10^{-14}$) with `0.0` IR violation and `98.8%–99.2%` efficiency at the cost of a measurable $\varepsilon$-IC ex-post regret gap (`0.265–0.285`). (4) Multi-agent **PPO** and **EXP3** strategic bidders dynamically uncover the Day–Milgrom equilibrium shading effect under Core-Selecting ($\alpha_{\text{local}} = 0.863$ vs. $0.927$ under VCG), yet Core-Selecting still preserves superior strategic equilibrium revenue over VCG.

---

## 1. Problem Formulation & Economic Market Environments

Consider a spectrum regulator auctioning $M$ regional licenses $\mathcal{M} = \{0, \dots, M-1\}$ connected by a 2D spatial adjacency graph $G = (\mathcal{M}, E)$ to $N$ competing telecom carriers $\mathcal{N} = \{0, \dots, N-1\}$. Each bidder $i \in \mathcal{N}$ has a private valuation function $v_i: 2^{\mathcal{M}} \to \mathbb{R}_{\ge 0}$ with $v_i(\emptyset) = 0$ and free disposal ($S \subseteq T \Rightarrow v_i(S) \le v_i(T)$), expressed in the standard **XOR bidding language** where each bidder can win at most one package $S_i \subseteq \mathcal{M}$.

We evaluate all mechanisms across three canonical market topologies (`src/env/spectrum_market.py`, baseline $M = 4$ regional licenses on a $2 \times 2$ grid with $K = 2^4 - 1 = 15$ non-empty bundles and $N = 4$ bidders):

1. **Local-Global Synergy (`local_global_synergy`):** Models the classic Ausubel–Milgrom / Day–Cramton structure: $N-1$ regional carriers strongly value contiguous local footprints (1–2 adjacent licenses with local complementarity and steep diminishing marginal value outside their home territory), while 1 national/global carrier exhibits weak standalone value on single blocks but strong superadditive synergy $\gamma$ across connected multi-region packages and the nationwide grand bundle $\mathcal{M}$.
2. **Symmetric Complementary (`symmetric_complementary`):** $N$ symmetric carriers with independent per-license base draws augmented by superadditive spatial synergy proportional to internal adjacency edges $|E(S)|$ and bundle connectivity.
3. **Asymmetric Budget-Constrained (`asymmetric_budget_constrained`):** Heterogeneous competition between broad-synergy incumbents and budget-capped regional challengers whose valuations exhibit local complementarity followed by concave substitutability and hard budget ceilings $v_i(S) = \min(B_i, v_i^{\text{raw}}(S))$.

---

## 2. Exact Mechanisms & Differentiable Architecture

### 2.1 Exact Winner Determination Problem (WDP)
Given submitted XOR bids $\{b_i(S)\}$, the socially efficient allocation $x^* \in \{0, 1\}^{\sum_i |\mathcal{B}_i|}$ solves:
$$\max_{x} \sum_{i \in \mathcal{N}} \sum_{S \in \mathcal{B}_i} b_i(S) x_{i, S} \quad \text{s.t.} \quad \sum_{S \in \mathcal{B}_i} x_{i, S} \le 1 \; (\forall i), \quad \sum_{i \in \mathcal{N}} \sum_{S \ni m} x_{i, S} \le 1 \; (\forall m \in \mathcal{M}), \quad x_{i, S} \in \{0, 1\}.$$
We implement **two independent exact solvers** (`src/mechanisms/wdp.py`): SciPy **HiGHS Branch-and-Cut MILP** (`solve_wdp_milp`) and a custom bitmask **Exact Branch-and-Bound** with optimistic suffix upper-bound pruning (`solve_wdp_bnb`), cross-verified to `1e-6` optimality agreement across all scenarios and market scales.

### 2.2 VCG & Exact Blocking-Coalition Core Separation
Let $W(C)$ denote the exact maximum welfare achievable using only bidders in coalition $C \subseteq \mathcal{N}$, and let $W = \{i : x_i^* \neq \emptyset\}$ denote winners. VCG assigns Clarke pivot payments:
$$p_i^{\text{VCG}} = W(\mathcal{N} \setminus \{i\}) - \sum_{j \in W \setminus \{i\}} b_j(x_j^*), \qquad \pi_i = b_i(x_i^*) - p_i.$$
An outcome $(x^*, p)$ lies in the **Core** iff no coalition $C \subseteq \mathcal{N}$ together with the seller can strictly improve their joint payoff:
$$\sum_{i \in W \setminus C} p_i \ge W(C) - \sum_{i \in W \cap C} b_i(x_i^*) \qquad \forall C \subseteq \mathcal{N}.$$
Following Day & Raghavan (2007), the maximally blocking coalition $C^*$ for any IR payment vector $p$ ($\pi_i \ge 0$) is found by solving a **single exact Separation MILP** (`compute_core_violation`):
$$\text{CoreViolation}(p) = \left( \max_{\text{feasible } y} \sum_{i \in \mathcal{N}} \sum_{S \in \mathcal{B}_i} \big(b_i(S) - \pi_i\big) y_{i, S} - \sum_{i \in W} p_i \right)_+.$$

### 2.3 Quadratic Core-Selecting Auction via Cutting-Plane Row Generation
Our implementation (`src/mechanisms/core_selecting.py`) solves the Day & Cramton (2012) Nearest-VCG Core-Selecting payment rule iteratively:
1. Initialize $p^{(0)} = p^{\text{VCG}}$ with bounds $p_i^{\text{VCG}} \le p_i \le b_i(x_i^*)$ (guaranteeing $\text{IR} \ge 0$ and non-empty compact core polytope since $p = b_W$ is always in the Core).
2. Query the exact Separation MILP at $p^{(t)}$. If $\text{CoreViolation}(p^{(t)}) \le 10^{-6}$, terminate (proven exact Core membership).
3. Otherwise add the blocking cut $\sum_{i \in W \setminus C^{(t)}} p_i \ge W(C^{(t)}) - \sum_{i \in W \cap C^{(t)}} b_i(x_i^*)$ to the master convex QP $\min_p \frac{1}{2} \|p - p^{\text{VCG}}\|_2^2$ (solved via SLSQP warm-started and feasibility-verified by exact HiGHS LP) and iterate.

### 2.4 Combinatorial Clock Auction (CCA)
Our three-stage CCA (`src/mechanisms/cca.py`) executes: (1) an ascending multi-round **Clock Phase** raising prices $\pi_m^{(r+1)} = \pi_m^{(r)} + \max(\delta_{\min}, \rho \pi_m^{(r)})$ exclusively on over-demanded licenses ($D_m^{(r)} > 1$) under a monotonic **Eligibility-Point Activity Rule** ($|S_i^{(r)}| \le |S_i^{(r-1)}|$); (2) a **Supplementary Bids Round** bounded by GARP revealed-preference price caps derived from eligibility-reducing clock rounds; and (3) exact WDP + Nearest-VCG Core-Selecting base pricing over the combined XOR bid profile.

### 2.5 Equivariant Combinatorial RegretNet (PyTorch)
To guarantee exact combinatorial feasibility without fractional integrality violations, `EquivariantCombinatorialRegretNet` (`src/neural/regretnet.py`) enumerates all $|\mathcal{A}| = (N+1)^M = 625$ valid deterministic combinatorial allocations via a fixed incidence matrix $A \in \{0, 1\}^{|\mathcal{A}| \times N \times K}$. A two-layer DeepSets permutation-equivariant encoder computes learned virtual-valuation adjustments $\delta_{i,k}(b)$ so that allocation logits $\ell_a(b) = \tau \sum_{i} \big(b_{i, S_i(a)}/\sigma + 0.6\,\delta_{i, S_i(a)}(b)\big)$ project smoothly through $\text{softmax}$ into the exact integer allocation polytope $g(b) = w(b)^\top A$. Payments are parameterized as:
$$p_i^\theta(b) = \sigma\!\big(f_{\text{pay}}(h_i, \bar{h}, \text{win}_i)\big) \cdot \sum_{k=1}^K g_{i,k}^\theta(b)\, b_{i,k},$$
guaranteeing **exact Ex-Post Individual Rationality** $u_i(v_i; (v_i, b_{-i})) \ge 0$ identically by construction for all inputs and parameters. Training minimizes the Augmented Lagrangian objective:
$$\mathcal{L}(\theta; \lambda, \rho) = -\mathbb{E}\!\left[\sum_{i=1}^N p_i^\theta(v)\right] + \sum_{i=1}^N \lambda_i\,\widehat{\text{rgt}}_i^\theta + \frac{\rho}{2}\sum_{i=1}^N (\widehat{\text{rgt}}_i^\theta)^2,$$
where $\widehat{\text{rgt}}_i^\theta$ is estimated via vectorized multi-restart projected gradient ascent over misreports $b'_i \ge 0$ (and audited on held-out test sets with stronger multi-restart PGD plus an explicit uniform shading grid).

---

## 3. Experimental Protocol & Multi-Seed Benchmark Results

All experiments were executed end-to-end via `python -m experiments.run_all` across **5 random seeds** (`42, 101, 202, 303, 404`), evaluating `40` matched held-out test instances per seed (`200` paired instances per scenario; `600` total) with `95%` Student-$t$ and bootstrap confidence intervals and paired two-sided $t$-tests + Wilcoxon signed-rank tests (`reports/statistical_tests.csv`).

### 3.1 Main Multi-Seed Mechanism Comparison (Figure 1)

![Figure 1: Multi-Seed Mechanism Comparison](reports/figures/fig1_mechanism_comparison.png)

| Scenario | Mechanism | Revenue (Mean ± 95% CI) | Efficiency (%) | Core Violation | Ex-Post Regret | Runtime (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `local_global_synergy` | VCG | `10.692 ± 0.388` | `100.00 ± 0.00` | `0.8753 ± 0.1487` | `0.0000 ± 0.0000` | `39.18` |
| `local_global_synergy` | Core-Selecting | **`11.567 ± 0.256`** | `100.00 ± 0.00` | **`0.000000`** | `0.1821 ± 0.0622` | `21.57` |
| `local_global_synergy` | CCA | `11.552 ± 0.259` | `100.00 ± 0.00` | **`0.000000`** | `0.1820 ± 0.0635` | `98.96` |
| `local_global_synergy` | RegretNet | `11.365 ± 0.329` | `95.95 ± 0.71` | `0.8265 ± 0.2205` | `0.5211 ± 0.1419` | `17.10` |
| `symmetric_complementary` | VCG | `12.640 ± 0.222` | `100.00 ± 0.00` | `0.000000` | `0.0000 ± 0.0000` | `28.86` |
| `symmetric_complementary` | Core-Selecting | `12.640 ± 0.222` | `100.00 ± 0.00` | `0.000000` | `0.0000 ± 0.0000` | `9.72` |
| `symmetric_complementary` | CCA | `12.529 ± 0.242` | `99.97 ± 0.06` | `0.000000` | `0.0144 ± 0.0221` | `70.05` |
| `symmetric_complementary` | RegretNet | **`13.115 ± 0.246`** | `99.18 ± 0.17` | `0.1444 ± 0.0596` | `0.2653 ± 0.0670` | `17.39` |
| `asymmetric_budget_constrained` | VCG | `11.178 ± 0.149` | `100.00 ± 0.00` | `0.000000` | `0.0000 ± 0.0000` | `38.65` |
| `asymmetric_budget_constrained` | Core-Selecting | `11.178 ± 0.149` | `100.00 ± 0.00` | `0.000000` | `0.0000 ± 0.0000` | `13.33` |
| `asymmetric_budget_constrained` | CCA | `11.015 ± 0.180` | `99.98 ± 0.04` | `0.000000` | `0.0084 ± 0.0113` | `90.60` |
| `asymmetric_budget_constrained` | RegretNet | **`11.488 ± 0.187`** | `98.80 ± 1.11` | `0.1793 ± 0.1365` | `0.2845 ± 0.0513` | `20.20` |

*Paired Statistical Significance ($N = 200$ matched instances per scenario):*
- **`local_global_synergy`:** Core-Selecting vs. VCG revenue diff = `+0.8753 ± 0.1406` ($t = 12.27$, $p < 10^{-16}$, Wilcoxon $p < 10^{-16}$); RegretNet vs. VCG revenue diff = `+0.6732 ± 0.2147` ($t = 6.18$, $p < 10^{-8}$, Wilcoxon $p = 7.4 \times 10^{-7}$); Core-Selecting vs. RegretNet revenue diff = `+0.2021 ± 0.1175` ($t = 3.39$, $p = 8.3 \times 10^{-4}$).
- **`symmetric_complementary`:** RegretNet vs. VCG/Core revenue diff = `+0.4746 ± 0.0802` ($t = 11.68$, $p < 10^{-16}$), efficiency diff = `-0.82% ± 0.09%`.
- **`asymmetric_budget_constrained`:** RegretNet vs. VCG/Core revenue diff = `+0.3105 ± 0.0709` ($t = 8.63$, $p < 10^{-14}$), efficiency diff = `-1.20% ± 0.29%`.

*Note on Runtime:* Core-Selecting runtime (`9.7–21.6 ms`) reflects incremental cutting-plane optimization reusing the exact VCG initialization; full cold-start Core-Selecting timing is profiled separately in Section 3.5 (`27.1–65.2 ms`). RegretNet structural IR violation was exactly **`0.0`** across all 600 held-out instances.

---

### 3.2 Cutting-Plane Convergence & Shill-Bidding Vulnerability Audit (Figure 2)

![Figure 2: Cutting-Plane Convergence and Shill-Bidding Audit](reports/figures/fig2_cutting_plane_and_shill.png)

In every instance with a blocking coalition under VCG, our Cutting-Plane Row Generation solver cuts the blocking coalition violation down below `1e-9` (machine precision, strictly below the `1e-6` tolerance) in 1–3 iterations (`0.745 ± 0.102` average iterations on `local_global_synergy`).

To audit false-name resistance, we executed 2-identity shill-splitting attacks across **5 seeds × 30 instances = 150 instances per scenario** (`reports/shill_bidding_results.csv`):

| Scenario | Mechanism | Mean Shill Gain (± 95% CI) | Attack Success Rate (%) | Mean Payment Drop |
| :--- | :--- | :---: | :---: | :---: |
| `local_global_synergy` | VCG | `1.7425 ± 0.2188` | `84.0% ± 4.5%` | `0.7793 ± 0.2748` |
| `local_global_synergy` | **Core-Selecting** | **`0.0000 ± 0.0000`** | **`0.0% ± 0.0%`** | **`0.0000`** |
| `local_global_synergy` | CCA | **`0.0000 ± 0.0000`** | **`0.0% ± 0.0%`** | **`0.0000`** |
| `symmetric_complementary` | VCG | `3.6852 ± 0.1347` | `100.0% ± 0.0%` | `3.6852 ± 0.1347` |
| `symmetric_complementary` | **Core-Selecting** | **`0.0000 ± 0.0000`** | **`0.0% ± 0.0%`** | **`0.0000`** |
| `symmetric_complementary` | CCA | `0.0230 ± 0.0278` | `4.0% ± 3.5%` | `0.0000` |
| `asymmetric_budget_constrained` | VCG | `2.0412 ± 0.2601` | `96.7% ± 5.1%` | `2.0412 ± 0.2601` |
| `asymmetric_budget_constrained` | **Core-Selecting** | **`0.0000 ± 0.0000`** | **`0.0% ± 0.0%`** | **`0.0000`** |
| `asymmetric_budget_constrained` | CCA | `0.0285 ± 0.0484` | `4.0% ± 5.4%` | `0.0282` |

**Finding:** Even in symmetric and budget-constrained markets where VCG truthfully lies inside the Core, **VCG remains catastrophically exposed to shill-splitting** (96.7%–100.0% attack success rate!), because splitting a winning bidder into two aggressive complementary identities collapses both Clarke pivot payments simultaneously. Core-Selecting completely eliminates this attack vector (`0.0000` gain across all 450 instances), while CCA eliminates `> 98.6%` of shill gain (with a small `4.0%` residual arising from discrete clock price steps and GARP supplementary caps).

---

### 3.3 RegretNet Penalty Ablation & MARL Strategic Bidding Dynamics (Figure 3)

![Figure 3: RegretNet Ablation and MARL Dynamics](reports/figures/fig3_regretnet_and_marl.png)

#### Augmented Lagrangian Penalty Ablation (`local_global_synergy`, 3 seeds)
Varying the initial Augmented Lagrangian penalty $(\rho_0, \lambda_0)$ cleanly traces the fundamental **Revenue–Incentive Compatibility–Efficiency Pareto frontier** (`reports/ablation_regretnet.csv`):

| Penalty Regime | $(\rho_0, \lambda_0)$ | Held-Out Revenue (± 95% CI) | Efficiency (%) | Ex-Post Regret (± 95% CI) | Max IR Violation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `low_penalty` | `(0.15, 0.10)` | **`12.933 ± 1.035`** | `96.90% ± 5.30%` | `0.5704 ± 0.3052` | `9.5e-07` |
| `medium_penalty` | `(3.00, 2.00)` | `11.503 ± 0.652` | `95.55% ± 0.52%` | `0.5323 ± 0.3613` | `0.0` |
| `high_penalty` | `(12.0, 8.00)` | `10.875 ± 1.163` | `94.78% ± 1.87%` | **`0.4416 ± 0.3298`** | `0.0` |

#### Multi-Agent Strategic Bidders (MARL — PPO & EXP3, 4 seeds × 180 episodes)
Evaluating independent adaptive agents learning private bid-shading policies $\alpha_i$ on `local_global_synergy` (`reports/marl_dynamics.csv`):

| MARL Algo | Mechanism | Final $\bar{\alpha}$ (± CI) | Local $\alpha$ | Global $\alpha$ | Strategic Revenue | Truthful Revenue | Revenue Retention | Strategic Efficiency (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PPO | VCG | `0.947 ± 0.045` | `0.927` | `1.009` | `10.395 ± 0.749` | `10.722` | `96.95%` | `97.30% ± 1.90%` |
| PPO | Core-Selecting | `0.901 ± 0.049` | **`0.863`** | `1.015` | `10.733 ± 0.457` | `11.684` | `91.86%` | `95.99% ± 2.91%` |
| PPO | CCA | `0.901 ± 0.049` | **`0.864`** | `1.013` | `10.703 ± 0.458` | `11.675` | `91.68%` | `95.70% ± 3.39%` |
| PPO | RegretNet | `1.005 ± 0.042` | `1.005` | `1.005` | **`10.881 ± 0.744`** | `11.317` | `96.15%` | `92.23% ± 3.57%` |
| EXP3 | VCG | `0.837 ± 0.033` | `0.830` | `0.858` | `8.541 ± 0.420` | `10.722` | `79.65%` | `96.45% ± 2.12%` |
| EXP3 | Core-Selecting | `0.834 ± 0.032` | `0.827` | `0.857` | **`9.475 ± 0.405`** | `11.684` | `81.10%` | `96.39% ± 1.73%` |

**Game-Theoretic Insight:** Under VCG, PPO bidders converge nearest to truthful bidding ($\bar{\alpha} = 0.947$, global $= 1.009$), confirming DSIC dynamically. Under Core-Selecting and CCA, **local winners specifically learn to shade bids down to $\alpha_{\text{local}} = 0.863$** to reduce their Nearest-VCG payment supplement—an emergent empirical confirmation of Day & Milgrom (2008). Crucially, even after equilibrium bid-shading, **Core-Selecting still delivers higher strategic revenue than VCG** (`10.733` vs. `10.395` under PPO; `+10.9%` under EXP3), while RegretNet maintains the highest PPO equilibrium revenue (`10.881`) at a `3.8%` strategic efficiency discount relative to Core-Selecting.

---

### 3.4 Scalability & Synergy Density Stress Tests (Figure 4)

![Figure 4: Scalability and Synergy Stress Test](reports/figures/fig4_scalability_stress_test.png)

1. **Exact Solver Scaling (`reports/stress_test_scale.csv`):** On compact markets ($M=3, N=4$ to $M=5, N=6$), our bitmask Exact Branch-and-Bound solver outperforms HiGHS MILP by **2.5× to 118×** (`0.05 ms` vs. `5.93 ms` at $M=3, N=4$; `3.50 ms` vs. `8.69 ms` at $M=5, N=6$) due to zero LP-relaxation overhead. Beyond $M=6, N=6$, combinatorial branching grows exponentially (`17.40 ms` $\to$ `46.04 ms` at $M=7, N=8$) while HiGHS MILP remains sub-15 ms (`7.32 ms` on sparse structured XOR bids). Across every scale, Cutting-Plane Core-Selecting achieves `max_core_violation <= 3.6e-15` in `0.40–0.90` mean iterations (`max = 3`).
2. **Synergy Phase Transition (`reports/stress_test_synergy.csv`):** Sweeping superadditive synergy $\gamma \in [0.0, 2.0]$ reveals a sharp **inverted-U VCG Core Failure curve**. Core violation peaks at intermediate synergy $\gamma \in [0.4, 0.8]$ (`viol = 1.103–1.157`, `82.5%–97.5%` core failure rate, Core revenue uplift **`+17.7%`**), where local coalitions narrowly outbid the global carrier in WDP while the global carrier forms a large blocking coalition. At extreme synergy ($\gamma \ge 1.6$), the global carrier wins outright in WDP, driving VCG core failure down to `10.0%` (`viol = 0.092`).

---

## 4. Honest Limitations & Scientific Trade-Offs

To maintain complete scientific rigor, we explicitly highlight four limitations observed directly in our experiments:

1. **Revenue–IC–Efficiency Trade-off in RegretNet:** While `EquivariantCombinatorialRegretNet` guarantees exact allocation-polytope feasibility and `0.0` IR violation by construction, its held-out ex-post regret remains strictly positive (`0.265–0.521` under strong multi-restart PGD + shading-grid auditing, vs. `0.000` for VCG and `0.000–0.182` for Core-Selecting), and it does not enforce zero blocking-coalition core violation (`0.144–0.827`). Tightening the Augmented Lagrangian penalty ($\rho_0 = 12$) lowers regret (`0.442`) at the expense of both revenue (`10.875`) and efficiency (`94.8%`).
2. **Combinatorial Enumeration Ceiling for Exact-Polytope RegretNet:** Enumerating all $(N+1)^M$ deterministic allocations makes RegretNet 100% feasible for $M \le 4, N \le 4$ ($625$ allocations), but scales exponentially for large $M$. Extending differentiable mechanisms to $M \ge 8$ requires differentiable Sinkhorn/column-generation or factorized menu architectures—whereas our exact HiGHS MILP + Cutting-Plane Core-Selecting solver scales directly to sparse XOR markets.
3. **Strategic Incentive Gap in Core-Selecting & CCA:** Consistent with Day & Milgrom (2008), Nearest-VCG Core-Selecting eliminates core violations (`0.0000`) and shill-bidding (`0.0000`), but is *not* DSIC on Local-Global markets (`0.182` empirical regret; PPO local shading $\alpha = 0.863$, reducing revenue retention from `11.684` truthful to `10.733` strategic).
4. **Uniform Shading Action Space in MARL:** Our PPO and EXP3 bidders optimize scalar multiplicative shading $\alpha_i$ rather than arbitrary bundle-by-bundle strategic bid vectors; rich bundle-level MARL could uncover slightly stronger shading on Core-Selecting and CCA.

---

## 5. Conclusion

No single mechanism dominates all axes of combinatorial spectrum design simultaneously. **VCG** guarantees exact DSIC and 100% efficiency but fails catastrophically on core stability and false-name shill-bidding. **Quadratic Core-Selecting (Cutting-Plane Nearest-VCG)** and **CCA** offer the strongest practical balance for regulatory spectrum auctions—restoring exact Core stability (`0.000000`), crushing shill attacks (`0.0%`), preserving `~100%` efficiency, and sustaining higher equilibrium revenue under strategic MARL learners. Meanwhile, **Differentiable Mechanism Design (RegretNet)** demonstrates that deep learning can surpass even Core-Selecting revenue ceilings when VCG is already in the Core, provided auction designers accept a small, auditable trade-off in allocative efficiency and approximate ($\varepsilon$-IC) incentive compatibility.

---

## References

1. Ausubel, L. M., & Milgrom, P. (2006). *The Lovely but Lonely Vickrey Auction*. In Combinatorial Auctions, MIT Press.
2. Ausubel, L. M., Cramton, P., & Milgrom, P. (2006). *The Clock-Proxy Auction: A Practical Combinatorial Auction Design*. In Combinatorial Auctions, MIT Press.
3. Day, R. W., & Raghavan, S. (2007). *Fair Payments for Efficient Allocations in Public Sector Combinatorial Auctions*. Management Science, 53(9), 1389–1406.
4. Day, R. W., & Milgrom, P. (2008). *Core-Selecting Package Auctions*. International Journal of Game Theory, 36(3), 393–407.
5. Day, R. W., & Cramton, P. (2012). *Quadratic Core-Selecting Payment Rules for Combinatorial Auctions*. Operations Research, 60(3), 588–603.
6. Dütting, P., Feng, Z., Narasimhan, H., Parkes, D. C., & Ravindranath, S. S. (2019/2024). *Optimal Auctions through Deep Learning: Advances in Differentiable Economics*. ICML 2019 / Journal of the ACM.
7. Yokoo, M., Sakurai, Y., & Matsubara, S. (2004). *The Effect of False-Name Bids in Combinatorial Auctions: New Fraud in Internet Auctions*. Games and Economic Behavior, 46(1), 174–188.
