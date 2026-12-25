"""Generate 4 Publication-Quality PNG Figures & Interactive Plotly Dashboard.

Reads the real experiment outputs from ``reports/benchmark_results.json`` and
produces:
  1. ``reports/figures/fig1_mechanism_comparison.png``
  2. ``reports/figures/fig2_cutting_plane_and_shill.png``
  3. ``reports/figures/fig3_regretnet_and_marl.png``
  4. ``reports/figures/fig4_scalability_stress_test.png``
  5. ``dashboard/index.html`` (Plotly CDN interactive dashboard < 300 KB)

Usage:
    python -m experiments.generate_visuals
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
DASH_DIR = ROOT / "dashboard"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DASH_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#cbd5e1",
        "figure.dpi": 300,
    }
)

MECH_COLORS = {
    "vcg": "#dc2626",
    "core_selecting": "#2563eb",
    "cca": "#059669",
    "regretnet": "#7c3aed",
}
MECH_LABELS = {
    "vcg": "VCG (Clarke Pivot)",
    "core_selecting": "Core-Selecting (Nearest-VCG)",
    "cca": "CCA (Clock + Core)",
    "regretnet": "RegretNet (PyTorch)",
}
SCENARIO_LABELS = {
    "local_global_synergy": "Local-Global\nSynergy",
    "symmetric_complementary": "Symmetric\nComplementary",
    "asymmetric_budget_constrained": "Asymmetric\nBudget-Cap",
}


def _load_results() -> Dict[str, Any]:
    with open(REPORTS_DIR / "benchmark_results.json", "r", encoding="utf-8") as f:
        return json.load(f)


def plot_fig1_mechanism_comparison(data: Dict[str, Any]) -> None:
    """Figure 1: Revenue, Allocative Efficiency, Core Violation & Ex-Post Regret."""
    rows = data["benchmark"]["summary"]
    scenarios = data["metadata"]["scenarios"]
    mechs = ["vcg", "core_selecting", "cca", "regretnet"]

    lookup = {(r["scenario"], r["mechanism"]): r for r in rows}

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    x = np.arange(len(scenarios))
    width = 0.19

    panels = [
        (axes[0, 0], "revenue_mean", "revenue_ci95", "(a) Seller Revenue (Mean +/- 95% CI)", "Expected Seller Revenue"),
        (axes[0, 1], "efficiency_pct_mean", "efficiency_pct_ci95", "(b) Allocative Efficiency (% of Exact WDP)", "Allocative Efficiency (%)"),
        (axes[1, 0], "core_violation_mean", "core_violation_ci95", "(c) Blocking Coalition Core Violation", "Mean Core Violation Gap"),
        (axes[1, 1], "ex_post_regret_mean", "ex_post_regret_ci95", "(d) Empirical Ex-Post Regret (IC Gap)", "Mean Ex-Post Regret"),
    ]

    for ax, mean_key, ci_key, title, ylabel in panels:
        for idx_m, mech in enumerate(mechs):
            means = [lookup[(s, mech)][mean_key] for s in scenarios]
            cis = [lookup[(s, mech)][ci_key] for s in scenarios]
            offset = (idx_m - 1.5) * width
            bars = ax.bar(
                x + offset,
                means,
                width=width * 0.92,
                yerr=cis,
                capsize=3,
                color=MECH_COLORS[mech],
                alpha=0.90,
                label=MECH_LABELS[mech],
                edgecolor="#0f172a",
                linewidth=0.5,
            )
            for bar, val, ci in zip(bars, means, cis):
                label_txt = f"{val:.1f}" if "efficiency" in mean_key else (f"{val:.3f}" if val < 1.0 else f"{val:.2f}")
                pad = 0.8 if "efficiency" in mean_key else 0.025 * max(1.0, max(means))
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + ci + pad,
                    label_txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    color="#1e293b",
                    rotation=0,
                )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
        ax.grid(True, axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if "efficiency" in mean_key:
            ax.set_ylim(50, 108)
        else:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(0, ymax * 1.15)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), fontsize=9.5)
    fig.suptitle(
        "Combinatorial Spectrum Auctions: Exact, Core-Selecting, Clock, and Differentiable Mechanisms (5 Seeds)",
        fontsize=13,
        fontweight="bold",
        y=1.07,
    )
    out = FIG_DIR / "fig1_mechanism_comparison.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_fig2_cutting_plane_and_shill(data: Dict[str, Any]) -> None:
    """Figure 2: Cutting-Plane Row Generation Convergence & Shill-Bidding Audit."""
    traces = data["benchmark"]["cutting_plane_traces"]
    shill_rows = data["shill_bidding"]
    scenarios = data["metadata"]["scenarios"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)

    # Panel A: Cutting-plane convergence trajectories + mean envelope
    max_len = max((len(t["trace"]) for t in traces), default=1)
    padded_viols = []
    for idx_t, tr in enumerate(traces):
        iters = [step["iteration"] for step in tr["trace"]]
        viols = [max(step["core_violation"], 1e-9) for step in tr["trace"]]
        ax1.plot(
            iters,
            viols,
            color="#94a3b8",
            alpha=0.45,
            linewidth=1.1,
            label="Individual instances" if idx_t == 0 else None,
        )
        # Pad converged tail with 1e-9 for clean mean aggregation
        pad = viols + [1e-9] * (max_len - len(viols))
        padded_viols.append(pad)

    if padded_viols:
        arr = np.array(padded_viols)
        mean_v = np.mean(arr, axis=0)
        xs = np.arange(max_len)
        ax1.plot(
            xs,
            mean_v,
            color="#2563eb",
            marker="o",
            linewidth=2.4,
            markersize=6,
            label="Mean Blocking Coalition Gap",
        )
    ax1.axhline(1e-6, color="#059669", linestyle="--", linewidth=1.3, label="Core Tolerance (1e-6)")
    ax1.set_yscale("log")
    ax1.set_ylim(3e-10, 20.0)
    ax1.set_xticks(list(range(max_len)))
    ax1.set_xticklabels([f"Iter {k}" + (" (VCG)" if k == 0 else " (Core)") for k in range(max_len)])
    ax1.set_xlabel("Cutting-Plane Row Generation Iteration")
    ax1.set_ylabel("Blocking Coalition Core Violation (log scale)")
    ax1.set_title("(a) Nearest-VCG Cutting-Plane Convergence to Core")
    ax1.grid(True, which="both", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Shill-bidding false-name profit gain across scenarios
    lookup_shill = {(r["scenario"], r["mechanism"]): r for r in shill_rows}
    mechs = ["vcg", "core_selecting", "cca"]
    x = np.arange(len(scenarios))
    width = 0.25

    for idx_m, mech in enumerate(mechs):
        gains = [lookup_shill[(s, mech)]["mean_shill_gain"] for s in scenarios]
        cis = [lookup_shill[(s, mech)]["shill_gain_ci95"] for s in scenarios]
        rates = [lookup_shill[(s, mech)]["attack_success_rate_pct"] for s in scenarios]
        offset = (idx_m - 1) * width
        bars = ax2.bar(
            x + offset,
            gains,
            width=width * 0.9,
            yerr=cis,
            capsize=3,
            color=MECH_COLORS[mech],
            alpha=0.9,
            edgecolor="#0f172a",
            linewidth=0.5,
            label=MECH_LABELS[mech],
        )
        for bar, g, ci, r in zip(bars, gains, cis, rates):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + ci + 0.08,
                f"{g:.2f}\n({r:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#1e293b",
            )

    ax2.set_title("(b) Shill-Bidding Gain & Attack Rate (%) — VCG vs Core")
    ax2.set_ylabel("Mean Attacker Profit Gain (Delta Utility)")
    ax2.set_ylim(0, 4.55)
    ax2.set_xticks(x)
    ax2.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out = FIG_DIR / "fig2_cutting_plane_and_shill.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_fig3_regretnet_and_marl(data: Dict[str, Any]) -> None:
    """Figure 3: RegretNet Augmented Lagrangian Dynamics & MARL Strategic Bidding."""
    ablation = data["ablation_regretnet"]
    marl = data["marl"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)

    # Panel A: RegretNet epoch-by-epoch Revenue & Ex-Post Regret (medium penalty)
    med_curve = ablation["curves"]["medium_penalty"]
    epochs = [e["epoch"] for e in med_curve]
    revs = [e["revenue"] for e in med_curve]
    rgts = [e["mean_regret"] for e in med_curve]

    ax1_r = ax1.twinx()
    l1 = ax1.plot(epochs, revs, color="#7c3aed", linewidth=2.2, label="Expected Revenue")
    l2 = ax1_r.plot(epochs, rgts, color="#ea580c", linewidth=2.0, linestyle="--", label="Mean Ex-Post Regret")
    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("Expected Seller Revenue", color="#7c3aed")
    ax1_r.set_ylabel("Mean Ex-Post Regret", color="#ea580c")
    ax1.set_title("(a) RegretNet Augmented Lagrangian")
    ax1.grid(True, alpha=0.4)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)
    ax1.spines["top"].set_visible(False)

    # Panel B: Augmented Lagrangian Penalty Ablation Pareto (Regret vs Revenue)
    ab_sum = ablation["summary"]
    regime_colors = {"low_penalty": "#f59e0b", "medium_penalty": "#7c3aed", "high_penalty": "#0f766e"}
    regime_prefixes = {
        "low_penalty": "Low Penalty",
        "medium_penalty": "Medium Penalty",
        "high_penalty": "High Penalty",
    }
    xs_rgt = [r["ex_post_regret_mean"] for r in ab_sum]
    ys_rev = [r["revenue_mean"] for r in ab_sum]
    ax2.plot(xs_rgt, ys_rev, color="#64748b", linestyle=":", linewidth=1.6, zorder=1)
    for r in ab_sum:
        lbl = r["regime"]
        ax2.errorbar(
            r["ex_post_regret_mean"],
            r["revenue_mean"],
            xerr=r["ex_post_regret_ci95"],
            yerr=r["revenue_ci95"],
            fmt="o",
            markersize=9,
            capsize=4,
            color=regime_colors[lbl],
            label=f"{regime_prefixes[lbl]} (rho0={r['rho_init']:.2g})\n(Eff={r['efficiency_pct_mean']:.1f}%)",
            zorder=3,
        )
    ax2.set_xlabel("Held-Out Ex-Post Regret (Lower = More IC)")
    ax2.set_ylabel("Held-Out Seller Revenue")
    ax2.set_title("(b) Revenue-IC Pareto Ablation")
    ax2.grid(True, alpha=0.45)
    ax2.legend(loc="best", fontsize=8.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: MARL PPO Strategic Bidders Shading Factor Dynamics
    trajs = marl["trajectories"]
    window = 12
    for mech in ("vcg", "core_selecting", "cca", "regretnet"):
        key = f"ppo_{mech}"
        if key not in trajs:
            continue
        sh = np.array(trajs[key]["mean_shading"], dtype=np.float64)
        smooth = np.convolve(sh, np.ones(window) / window, mode="valid")
        eps = np.arange(window - 1, len(sh))
        ax3.plot(
            eps,
            smooth,
            color=MECH_COLORS[mech],
            linewidth=2.1,
            label=MECH_LABELS[mech],
        )
    ax3.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1.1, label="Truthful (alpha = 1.0)")
    ax3.set_xlabel("Repeated Auction Episode")
    ax3.set_ylabel("Mean PPO Bid-Shading Factor (alpha)")
    ax3.set_title("(c) MARL PPO Strategic Shading Dynamics")
    ax3.set_ylim(0.55, 1.10)
    ax3.grid(True, alpha=0.45)
    ax3.legend(loc="lower right", fontsize=8.0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    out = FIG_DIR / "fig3_regretnet_and_marl.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_fig4_scalability_stress_test(data: Dict[str, Any]) -> None:
    """Figure 4: Market-Size Runtime Scaling (MILP vs B&B) & Synergy Sensitivity."""
    scale = data["stress_tests"]["scalability"]
    synergy = data["stress_tests"]["synergy_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), constrained_layout=True)

    # Panel A: Solver runtime scaling + cutting-plane iterations
    labels = [r["label"] for r in scale]
    x = np.arange(len(labels))
    milp_ms = [r["wdp_milp_ms"] for r in scale]
    bnb_ms = [r["wdp_bnb_ms"] for r in scale]
    core_ms = [r["core_total_ms"] for r in scale]
    iters = [r["core_iters_mean"] for r in scale]

    ax1.plot(x, milp_ms, marker="s", linewidth=2.1, color="#059669", label="WDP Exact HiGHS MILP (ms)")
    ax1.plot(x, bnb_ms, marker="^", linewidth=2.1, color="#ea580c", label="WDP Exact Branch-and-Bound (ms)")
    ax1.plot(x, core_ms, marker="o", linewidth=2.2, color="#2563eb", label="Core-Selecting Cutting-Plane Total (ms)")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15)
    ax1.set_ylabel("Solve Time per Instance (ms, log scale)")
    ax1.set_xlabel("Market Scale (M Licenses, N Bidders)")
    ax1.set_title("(a) Exact WDP & Core-Selecting Runtime Scaling")
    ax1.grid(True, which="both", alpha=0.4)

    ax1_r = ax1.twinx()
    ax1_r.bar(x, iters, width=0.36, alpha=0.22, color="#64748b", label="Mean Cutting-Plane Iters")
    ax1_r.set_ylabel("Mean Cutting-Plane Iterations", color="#475569")
    ax1_r.set_ylim(0, 1.35)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.9)
    ax1.spines["top"].set_visible(False)

    # Panel B: Synergy density sweep -> VCG collapse vs Core-Selecting resilience
    gammas = [r["synergy_strength"] for r in synergy]
    vcg_rev = [r["vcg_revenue"] for r in synergy]
    core_rev = [r["core_revenue"] for r in synergy]
    vcg_viol = [r["vcg_core_violation"] for r in synergy]

    ax2.plot(gammas, core_rev, marker="o", linewidth=2.3, color="#2563eb", label="Core-Selecting Revenue")
    ax2.plot(gammas, vcg_rev, marker="s", linewidth=2.3, color="#dc2626", label="VCG Revenue")
    ax2.fill_between(gammas, vcg_rev, core_rev, color="#2563eb", alpha=0.14, label="Core Revenue Uplift")
    ax2.set_xlabel("Superadditive Synergy Density (gamma)")
    ax2.set_ylabel("Expected Seller Revenue")
    ax2.set_title("(b) Synergy Stress Test: VCG Core Failure vs Core Revenue")
    ax2.grid(True, alpha=0.45)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        gammas,
        vcg_viol,
        marker="D",
        linestyle="--",
        linewidth=2.0,
        color="#b91c1c",
        label="VCG Core Violation Gap",
    )
    ax2_r.set_ylabel("VCG Blocking Coalition Violation", color="#b91c1c")
    ax2.set_ylim(4.0, 20.5)
    ax2_r.set_ylim(0.0, 1.45)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower center", ncol=2, fontsize=7.8)
    ax2.spines["top"].set_visible(False)

    out = FIG_DIR / "fig4_scalability_stress_test.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out}")


def build_interactive_dashboard(data: Dict[str, Any]) -> None:
    """Build compact (<300 KB) interactive Plotly CDN HTML dashboard."""
    # Trim payload to compact exact summaries + traces so HTML stays well under 300 KB
    compact = {
        "scenarios": data["metadata"]["scenarios"],
        "seeds": data["metadata"]["seeds"],
        "summary": data["benchmark"]["summary"],
        "stat_tests": data["benchmark"]["statistical_tests"],
        "cutting_plane": data["benchmark"]["cutting_plane_traces"][:10],
        "shill": data["shill_bidding"],
        "ablation": data["ablation_regretnet"],
        "marl": data["marl"],
        "stress": data["stress_tests"],
    }
    embedded_json = json.dumps(compact, separators=(",", ":"))

    # Compute headline KPIs directly from real Local-Global summary
    lg_rows = {
        r["mechanism"]: r
        for r in data["benchmark"]["summary"]
        if r["scenario"] == "local_global_synergy"
    }
    lg_shill = {
        r["mechanism"]: r
        for r in data["shill_bidding"]
        if r["scenario"] == "local_global_synergy"
    }
    rev_uplift_pct = 100.0 * (
        lg_rows["core_selecting"]["revenue_mean"] - lg_rows["vcg"]["revenue_mean"]
    ) / max(lg_rows["vcg"]["revenue_mean"], 1e-9)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Combinatorial Spectrum Auctions & Differentiable Mechanism Design</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }}
    header {{
      padding: 24px 32px; border-bottom: 1px solid var(--border);
      background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    }}
    header h1 {{ margin: 0 0 6px; font-size: 1.65rem; letter-spacing: -0.02em; }}
    header p {{ margin: 0; color: var(--muted); font-size: 0.95rem; }}
    .container {{ max-width: 1380px; margin: 0 auto; padding: 24px 28px 48px; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px; margin-bottom: 24px;
    }}
    .kpi {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px 18px;
    }}
    .kpi .label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
    .kpi .val {{ font-size: 1.55rem; font-weight: 700; margin: 4px 0; color: var(--accent); }}
    .kpi .sub {{ font-size: 0.82rem; color: #cbd5e1; }}
    .controls {{
      display: flex; align-items: center; gap: 14px; margin-bottom: 18px; flex-wrap: wrap;
    }}
    select {{
      background: var(--card); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 14px; font-size: 0.92rem;
    }}
    .grid-2 {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(540px, 1fr));
      gap: 20px; margin-bottom: 20px;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px;
    }}
    .card h2 {{ margin: 0 0 10px; font-size: 1.05rem; color: #e2e8f0; }}
    .plot {{ width: 100%; height: 370px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 8px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; }}
    footer {{ text-align: center; color: var(--muted); font-size: 0.82rem; margin-top: 28px; }}
  </style>
</head>
<body>
  <header>
    <h1>Combinatorial Spectrum Auctions &amp; Differentiable Mechanism Design</h1>
    <p>Interactive Multi-Seed Benchmark Dashboard — Exact WDP/VCG, Quadratic Core-Selecting (Cutting-Plane), CCA, PyTorch RegretNet &amp; MARL Strategic Bidders</p>
  </header>
  <div class="container">
    <div class="kpi-grid">
      <div class="kpi">
        <div class="label">Core-Selecting Revenue Uplift (Local-Global)</div>
        <div class="val">+{rev_uplift_pct:.1f}%</div>
        <div class="sub">Core {lg_rows['core_selecting']['revenue_mean']:.3f} vs VCG {lg_rows['vcg']['revenue_mean']:.3f}</div>
      </div>
      <div class="kpi">
        <div class="label">Exact Core Violation (Core-Selecting)</div>
        <div class="val">{lg_rows['core_selecting']['core_violation_mean']:.6f}</div>
        <div class="sub">vs VCG Core Violation: {lg_rows['vcg']['core_violation_mean']:.3f}</div>
      </div>
      <div class="kpi">
        <div class="label">RegretNet Held-Out Revenue &amp; Regret</div>
        <div class="val">{lg_rows['regretnet']['revenue_mean']:.3f}</div>
        <div class="sub">Ex-post Regret: {lg_rows['regretnet']['ex_post_regret_mean']:.4f} | Eff: {lg_rows['regretnet']['efficiency_pct_mean']:.1f}%</div>
      </div>
      <div class="kpi">
        <div class="label">Shill-Bidding Gain (Local-Global)</div>
        <div class="val">{lg_shill['core_selecting']['mean_shill_gain']:.4f}</div>
        <div class="sub">Core-Selecting vs VCG Shill Gain: {lg_shill['vcg']['mean_shill_gain']:.3f} ({lg_shill['vcg']['attack_success_rate_pct']:.1f}% rate)</div>
      </div>
    </div>

    <div class="controls">
      <label for="scenarioSelect"><strong>Active Market Scenario:</strong></label>
      <select id="scenarioSelect">
        <option value="local_global_synergy">Local-Global Synergy (Ausubel-Milgrom)</option>
        <option value="symmetric_complementary">Symmetric Complementary Spatial Market</option>
        <option value="asymmetric_budget_constrained">Asymmetric Budget-Constrained Market</option>
      </select>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>1. Revenue vs. Efficiency vs. Core Violation</h2>
        <div id="chartBench" class="plot"></div>
      </div>
      <div class="card">
        <h2>2. Cutting-Plane Convergence (Blocking Coalition Gap &rarr; 0)</h2>
        <div id="chartCutting" class="plot"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>3. RegretNet Augmented Lagrangian Training &amp; Penalty Ablation</h2>
        <div id="chartRegretNet" class="plot"></div>
      </div>
      <div class="card">
        <h2>4. MARL PPO Strategic Bid-Shading Dynamics</h2>
        <div id="chartMARL" class="plot"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>5. Shill-Bidding Vulnerability Audit (VCG vs Core vs CCA)</h2>
        <div id="chartShill" class="plot"></div>
      </div>
      <div class="card">
        <h2>6. Synergy Stress Test &amp; Exact Solver Runtime Scaling</h2>
        <div id="chartStress" class="plot"></div>
      </div>
    </div>

    <div class="card">
      <h2>Multi-Seed Benchmark Summary Table (5 Seeds, Mean &plusmn; 95% CI)</h2>
      <div style="overflow-x:auto;">
        <table id="summaryTable">
          <thead>
            <tr>
              <th>Scenario</th><th>Mechanism</th><th>Revenue (&plusmn;95% CI)</th>
              <th>Efficiency (%)</th><th>Core Violation</th><th>Ex-Post Regret</th><th>Runtime (ms)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <footer>
      Generated directly from real multi-seed experiments (<code>experiments/run_all.py</code>). Repository: combinatorial-spectrum-auction-marl.
    </footer>
  </div>

  <script>
    const DATA = {embedded_json};
    const MECH_ORDER = ["vcg", "core_selecting", "cca", "regretnet"];
    const MECH_NAMES = {{
      vcg: "VCG", core_selecting: "Core-Selecting", cca: "CCA", regretnet: "RegretNet"
    }};
    const MECH_COLORS = {{
      vcg: "#ef4444", core_selecting: "#3b82f6", cca: "#10b981", regretnet: "#a855f7"
    }};
    const DARK_LAYOUT = {{
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(15,23,42,0.5)",
      font: {{ color: "#e2e8f0", size: 11 }},
      margin: {{ l: 55, r: 50, t: 20, b: 48 }},
      legend: {{ orientation: "h", y: -0.22 }}
    }};

    function renderScenarioChart(scen) {{
      const rows = DATA.summary.filter(r => r.scenario === scen);
      const map = Object.fromEntries(rows.map(r => [r.mechanism, r]));
      const names = MECH_ORDER.map(m => MECH_NAMES[m]);
      Plotly.newPlot("chartBench", [
        {{
          name: "Seller Revenue", type: "bar", x: names,
          y: MECH_ORDER.map(m => map[m].revenue_mean),
          error_y: {{ type: "data", array: MECH_ORDER.map(m => map[m].revenue_ci95), visible: true }},
          marker: {{ color: "#3b82f6" }}
        }},
        {{
          name: "Core Violation", type: "bar", x: names,
          y: MECH_ORDER.map(m => map[m].core_violation_mean),
          marker: {{ color: "#ef4444" }}
        }},
        {{
          name: "Efficiency (%)", type: "scatter", mode: "lines+markers", x: names, yaxis: "y2",
          y: MECH_ORDER.map(m => map[m].efficiency_pct_mean),
          line: {{ color: "#10b981", width: 2.5 }}, marker: {{ size: 8 }}
        }}
      ], {{
        ...DARK_LAYOUT, barmode: "group",
        yaxis: {{ title: "Revenue / Core Violation", gridcolor: "#334155" }},
        yaxis2: {{ title: "Efficiency (%)", overlaying: "y", side: "right", range: [50, 105] }}
      }}, {{ responsive: true }});
    }}

    function renderStaticCharts() {{
      // 2. Cutting-plane traces
      const cpTraces = DATA.cutting_plane.map((tr, i) => ({{
        name: "Inst " + tr.instance_id, type: "scatter", mode: "lines+markers",
        x: tr.trace.map(s => s.iteration),
        y: tr.trace.map(s => Math.max(s.core_violation, 1e-9)),
        opacity: 0.65, line: {{ width: 1.6 }}, showlegend: i < 5
      }}));
      Plotly.newPlot("chartCutting", cpTraces, {{
        ...DARK_LAYOUT,
        xaxis: {{ title: "Cutting-Plane Iteration", gridcolor: "#334155" }},
        yaxis: {{ title: "Blocking Coalition Violation (log)", type: "log", gridcolor: "#334155" }}
      }}, {{ responsive: true }});

      // 3. RegretNet curves
      const med = DATA.ablation.curves.medium_penalty;
      Plotly.newPlot("chartRegretNet", [
        {{
          name: "Revenue (Medium Penalty)", type: "scatter", mode: "lines",
          x: med.map(e => e.epoch), y: med.map(e => e.revenue),
          line: {{ color: "#a855f7", width: 2.4 }}
        }},
        {{
          name: "Mean Ex-Post Regret", type: "scatter", mode: "lines", yaxis: "y2",
          x: med.map(e => e.epoch), y: med.map(e => e.mean_regret),
          line: {{ color: "#f97316", width: 2.0, dash: "dash" }}
        }}
      ], {{
        ...DARK_LAYOUT,
        xaxis: {{ title: "Epoch", gridcolor: "#334155" }},
        yaxis: {{ title: "Expected Revenue", gridcolor: "#334155" }},
        yaxis2: {{ title: "Ex-Post Regret", overlaying: "y", side: "right" }}
      }}, {{ responsive: true }});

      // 4. MARL PPO dynamics
      const marlTraces = MECH_ORDER.map(m => {{
        const tr = DATA.marl.trajectories["ppo_" + m];
        return {{
          name: MECH_NAMES[m], type: "scatter", mode: "lines",
          x: tr.episodes, y: tr.mean_shading,
          line: {{ color: MECH_COLORS[m], width: 2 }}
        }};
      }});
      Plotly.newPlot("chartMARL", marlTraces, {{
        ...DARK_LAYOUT,
        xaxis: {{ title: "Auction Episode", gridcolor: "#334155" }},
        yaxis: {{ title: "Mean PPO Shading Factor (alpha)", range: [0.5, 1.12], gridcolor: "#334155" }}
      }}, {{ responsive: true }});

      // 5. Shill-bidding audit
      const scens = DATA.scenarios;
      const shillMechs = ["vcg", "core_selecting", "cca"];
      const shillTraces = shillMechs.map(m => ({{
        name: MECH_NAMES[m], type: "bar", x: scens,
        y: scens.map(s => DATA.shill.find(r => r.scenario === s && r.mechanism === m).mean_shill_gain),
        marker: {{ color: MECH_COLORS[m] }}
      }}));
      Plotly.newPlot("chartShill", shillTraces, {{
        ...DARK_LAYOUT, barmode: "group",
        yaxis: {{ title: "Mean Shill-Bidding Gain", gridcolor: "#334155" }}
      }}, {{ responsive: true }});

      // 6. Synergy stress test
      const syn = DATA.stress.synergy_sweep;
      Plotly.newPlot("chartStress", [
        {{
          name: "Core-Selecting Revenue", type: "scatter", mode: "lines+markers",
          x: syn.map(r => r.synergy_strength), y: syn.map(r => r.core_revenue),
          line: {{ color: "#3b82f6", width: 2.5 }}
        }},
        {{
          name: "VCG Revenue", type: "scatter", mode: "lines+markers",
          x: syn.map(r => r.synergy_strength), y: syn.map(r => r.vcg_revenue),
          line: {{ color: "#ef4444", width: 2.5 }}
        }},
        {{
          name: "VCG Core Violation", type: "scatter", mode: "lines+markers", yaxis: "y2",
          x: syn.map(r => r.synergy_strength), y: syn.map(r => r.vcg_core_violation),
          line: {{ color: "#f59e0b", width: 2.0, dash: "dash" }}
        }}
      ], {{
        ...DARK_LAYOUT,
        xaxis: {{ title: "Synergy Density (gamma)", gridcolor: "#334155" }},
        yaxis: {{ title: "Expected Seller Revenue", gridcolor: "#334155" }},
        yaxis2: {{ title: "VCG Core Violation", overlaying: "y", side: "right" }}
      }}, {{ responsive: true }});

      // Populate summary table
      const tbody = document.querySelector("#summaryTable tbody");
      DATA.summary.forEach(r => {{
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${{r.scenario}}</td>
          <td><strong>${{MECH_NAMES[r.mechanism]}}</strong></td>
          <td>${{r.revenue_mean.toFixed(3)}} &plusmn; ${{r.revenue_ci95.toFixed(3)}}</td>
          <td>${{r.efficiency_pct_mean.toFixed(2)}}% &plusmn; ${{r.efficiency_pct_ci95.toFixed(2)}}%</td>
          <td>${{r.core_violation_mean.toFixed(6)}}</td>
          <td>${{r.ex_post_regret_mean.toFixed(4)}}</td>
          <td>${{r.runtime_ms_mean.toFixed(2)}}</td>
        `;
        tbody.appendChild(tr);
      }});
    }}

    const sel = document.getElementById("scenarioSelect");
    sel.addEventListener("change", () => renderScenarioChart(sel.value));
    renderScenarioChart(sel.value);
    renderStaticCharts();
  </script>
</body>
</html>
"""
    out_html = DASH_DIR / "index.html"
    out_html.write_text(html, encoding="utf-8")
    size_kb = out_html.stat().st_size / 1024.0
    print(f"  Saved {out_html} ({size_kb:.1f} KB)")


def main() -> None:
    data = _load_results()
    print("Generating publication-quality figures and interactive Plotly dashboard...")
    plot_fig1_mechanism_comparison(data)
    plot_fig2_cutting_plane_and_shill(data)
    plot_fig3_regretnet_and_marl(data)
    plot_fig4_scalability_stress_test(data)
    build_interactive_dashboard(data)
    print("All visuals generated successfully.")


if __name__ == "__main__":
    main()
