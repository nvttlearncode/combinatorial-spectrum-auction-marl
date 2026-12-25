"""Master Multi-Seed Scientific Experiment Pipeline.

Runs all rigorous mechanism design experiments and saves machine-readable
results into ``reports/``:
  1. Multi-seed benchmark (5 seeds x 3 market scenarios x 4 mechanisms:
     VCG, Core-Selecting Nearest-VCG, CCA, PyTorch RegretNet) with 95%
     Student-t and bootstrap CIs and paired statistical hypothesis tests.
  2. Cutting-Plane convergence trace (blocking coalition gap -> 0) and
     Shill-Bidding vulnerability audit (VCG vs. Core-Selecting vs. CCA).
  3. RegretNet Augmented Lagrangian penalty ablation (Low / Medium / High)
     and epoch-by-epoch training curves.
  4. MARL Strategic Bidders (PPO & EXP3) equilibrium dynamics under VCG,
     Core-Selecting, CCA, and trained RegretNet.
  5. Market-size scalability (HiGHS MILP vs. Exact Branch-and-Bound) and
     synergy-density stress tests.

Usage:
    python -m experiments.run_all
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from src.env.spectrum_market import AuctionInstance, SpectrumMarketGenerator
from src.mechanisms.wdp import solve_wdp_bnb, solve_wdp_milp
from src.mechanisms.vcg import solve_vcg
from src.mechanisms.core_selecting import solve_core_selecting
from src.mechanisms.cca import run_cca
from src.bidders.strategies import (
    evaluate_mechanism_ex_post_regret,
    evaluate_shill_bidding,
)
from src.bidders.marl import run_marl_simulation
from src.neural.trainer import (
    RegretNetConfig,
    evaluate_regretnet,
    train_regretnet,
)
from src.utils.stats import bootstrap_ci95, mean_ci95, paired_significance

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 101, 202, 303, 404]
SCENARIOS = [
    "local_global_synergy",
    "symmetric_complementary",
    "asymmetric_budget_constrained",
]


def _make_regretnet_marl_fn(model: torch.nn.Module):
    """Wrap a trained RegretNet into the MARL evaluation callback signature."""
    model.eval()

    def fn(bid_inst: AuctionInstance, true_inst: AuctionInstance) -> Tuple[float, float, List[float]]:
        b_mat = torch.from_numpy(bid_inst.to_dense_matrix().astype(np.float32)).unsqueeze(0)
        t_mat = true_inst.to_dense_matrix().astype(np.float64)
        with torch.no_grad():
            alloc_t, pay_t = model(b_mat)
        alloc_np = alloc_t.squeeze(0).numpy().astype(np.float64)
        pay_np = pay_t.squeeze(0).numpy().astype(np.float64)
        exp_true_vals = (alloc_np * t_mat).sum(axis=-1)
        welfare = float(np.sum(exp_true_vals))
        revenue = float(np.sum(pay_np))
        utilities = [float(exp_true_vals[i] - pay_np[i]) for i in range(true_inst.num_bidders)]
        return welfare, revenue, utilities

    return fn


def run_benchmark_experiments(
    n_test_per_seed: int = 50,
    n_regret_audit_per_seed: int = 20,
) -> Tuple[Dict[str, Any], torch.nn.Module, List[Dict[str, Any]]]:
    """Experiment 1: 5-seed x 3-scenario benchmark across VCG, Core, CCA, RegretNet."""
    print("=" * 72)
    print("[Exp 1] Running Multi-Seed Mechanism Design Benchmark (5 seeds x 3 scenarios)")
    print("=" * 72)

    all_seed_records: List[Dict[str, Any]] = []
    pooled_instance_metrics: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    cutting_plane_traces: List[Dict[str, Any]] = []
    rep_regretnet_model = None
    rep_training_curve: List[Dict[str, Any]] = []

    for scenario in SCENARIOS:
        pooled_instance_metrics[scenario] = {
            m: {"revenue": [], "efficiency": [], "core_violation": [], "regret": [], "runtime_ms": []}
            for m in ("vcg", "core_selecting", "cca", "regretnet")
        }
        use_role = scenario != "symmetric_complementary"

        for seed in SEEDS:
            t_s = time.perf_counter()
            gen = SpectrumMarketGenerator(
                scenario=scenario, num_items=4, num_bidders=4, seed=seed + 5000
            )
            test_instances = gen.sample_batch(n_test_per_seed)

            # Evaluate VCG, Core-Selecting, CCA on exact same test instances
            vcg_revs, vcg_effs, vcg_core, vcg_rgts, vcg_times = [], [], [], [], []
            core_revs, core_effs, core_core, core_rgts, core_times, core_iters = (
                [],
                [],
                [],
                [],
                [],
                [],
            )
            cca_revs, cca_effs, cca_core_sub, cca_core_true, cca_rgts, cca_times, cca_rounds = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            opt_welfares: List[float] = []

            for idx, inst in enumerate(test_instances):
                vcg_res = solve_vcg(inst, check_core=True)
                opt_w = max(vcg_res.welfare, 1e-12)
                opt_welfares.append(opt_w)

                core_res = solve_core_selecting(inst, mode="nearest_vcg", vcg_result=vcg_res)
                cca_res = run_cca(inst)

                vcg_revs.append(vcg_res.revenue)
                vcg_effs.append(1.0)
                vcg_core.append(vcg_res.core_violation)
                vcg_times.append(vcg_res.solve_time_ms)

                core_revs.append(core_res.revenue)
                core_effs.append(core_res.welfare / opt_w)
                core_core.append(core_res.core_violation)
                core_times.append(core_res.solve_time_ms)
                core_iters.append(core_res.iterations)

                cca_revs.append(cca_res.revenue)
                cca_effs.append(cca_res.allocative_efficiency)
                cca_core_sub.append(cca_res.core_violation_submitted)
                cca_core_true.append(cca_res.core_violation_true)
                cca_times.append(cca_res.solve_time_ms)
                cca_rounds.append(cca_res.clock_rounds)

                # Save interesting cutting-plane convergence traces (non-zero initial violation)
                if (
                    scenario == "local_global_synergy"
                    and seed == SEEDS[0]
                    and vcg_res.core_violation > 0.25
                    and len(cutting_plane_traces) < 15
                ):
                    cutting_plane_traces.append(
                        {
                            "instance_id": idx,
                            "initial_vcg_violation": float(vcg_res.core_violation),
                            "iterations": core_res.iterations,
                            "trace": [asdict(rec) for rec in core_res.trace],
                        }
                    )

                # Empirical ex-post regret audit on first n_regret_audit_per_seed instances
                if idx < n_regret_audit_per_seed:
                    r_vcg = evaluate_mechanism_ex_post_regret(inst, "vcg")
                    r_core = evaluate_mechanism_ex_post_regret(inst, "core_selecting")
                    r_cca = evaluate_mechanism_ex_post_regret(inst, "cca")
                    vcg_rgts.append(r_vcg.mean_regret)
                    core_rgts.append(r_core.mean_regret)
                    cca_rgts.append(r_cca.mean_regret)

            # Train & evaluate RegretNet fresh for this (scenario, seed)
            rn_cfg = RegretNetConfig(
                num_items=4,
                num_bidders=4,
                hidden_dim=48,
                num_train_samples=384,
                batch_size=128,
                epochs=55,
                lr=4e-3,
                rho_init=3.0,
                rho_max=100.0,
                rho_growth=1.12,
                lambda_init=2.0,
                lagrange_update_every=5,
                misreport_steps_train=8,
                misreport_lr_train=0.22,
                misreport_restarts_train=2,
                misreport_steps_eval=24,
                misreport_lr_eval=0.18,
                misreport_restarts_eval=4,
                use_role_embedding=use_role,
                seed=seed,
            )
            rn_model, rn_hist = train_regretnet(scenario, rn_cfg)
            rn_eval = evaluate_regretnet(rn_model, test_instances, rn_cfg, opt_welfares=opt_welfares)

            if scenario == "local_global_synergy" and seed == SEEDS[0]:
                rep_regretnet_model = rn_model
                rep_training_curve = [asdict(e) for e in rn_hist]

            # Record seed-level aggregates
            mech_payloads = [
                (
                    "vcg",
                    vcg_revs,
                    vcg_effs,
                    vcg_core,
                    vcg_rgts,
                    vcg_times,
                    0.0,
                    0.0,
                ),
                (
                    "core_selecting",
                    core_revs,
                    core_effs,
                    core_core,
                    core_rgts,
                    core_times,
                    float(np.mean(core_iters)),
                    0.0,
                ),
                (
                    "cca",
                    cca_revs,
                    cca_effs,
                    cca_core_sub,
                    cca_rgts,
                    cca_times,
                    float(np.mean(cca_rounds)),
                    float(np.mean(cca_core_true)),
                ),
                (
                    "regretnet",
                    rn_eval.per_instance_revenue,
                    rn_eval.per_instance_efficiency,
                    rn_eval.per_instance_core_violation,
                    rn_eval.per_instance_regret,
                    [rn_eval.eval_time_ms_per_instance] * len(test_instances),
                    0.0,
                    rn_eval.max_ir_violation,
                ),
            ]

            for m_name, revs, effs, cviol, rgts, rtimes, extra1, extra2 in mech_payloads:
                all_seed_records.append(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "mechanism": m_name,
                        "revenue": float(np.mean(revs)),
                        "efficiency_pct": float(np.mean(effs) * 100.0),
                        "core_violation": float(np.mean(cviol)),
                        "ex_post_regret": float(np.mean(rgts)),
                        "runtime_ms": float(np.mean(rtimes)),
                        "extra_iters_or_rounds": extra1,
                        "extra_diag": extra2,
                    }
                )
                pooled_instance_metrics[scenario][m_name]["revenue"].extend(revs)
                pooled_instance_metrics[scenario][m_name]["efficiency"].extend(
                    [e * 100.0 for e in effs]
                )
                pooled_instance_metrics[scenario][m_name]["core_violation"].extend(cviol)
                pooled_instance_metrics[scenario][m_name]["regret"].extend(rgts)
                pooled_instance_metrics[scenario][m_name]["runtime_ms"].extend(rtimes)

            dt = time.perf_counter() - t_s
            print(
                f"  [{scenario} | seed={seed}] VCG rev={np.mean(vcg_revs):.3f} (coreV={np.mean(vcg_core):.3f}) | "
                f"Core rev={np.mean(core_revs):.3f} (coreV={np.mean(core_core):.6f}, it={np.mean(core_iters):.2f}) | "
                f"CCA rev={np.mean(cca_revs):.3f} (eff={np.mean(cca_effs)*100:.1f}%) | "
                f"RegretNet rev={rn_eval.revenue:.3f} (eff={rn_eval.allocative_efficiency*100:.1f}%, "
                f"rgt={rn_eval.mean_ex_post_regret:.4f}, IR_viol={rn_eval.max_ir_violation:.1e}) [{dt:.1f}s]"
            )

    # Aggregate across seeds (mean, std, 95% Student-t CI, 95% bootstrap CI)
    df_seeds = pd.DataFrame(all_seed_records)
    summary_rows: List[Dict[str, Any]] = []
    for scenario in SCENARIOS:
        for mech in ("vcg", "core_selecting", "cca", "regretnet"):
            sub = df_seeds[(df_seeds["scenario"] == scenario) & (df_seeds["mechanism"] == mech)]
            row: Dict[str, Any] = {"scenario": scenario, "mechanism": mech, "n_seeds": len(sub)}
            for col in ("revenue", "efficiency_pct", "core_violation", "ex_post_regret", "runtime_ms", "extra_iters_or_rounds"):
                m, sd, ci = mean_ci95(sub[col].values)
                _, blo, bhi = bootstrap_ci95(pooled_instance_metrics[scenario][mech][
                    "efficiency" if col == "efficiency_pct" else ("regret" if col == "ex_post_regret" else (col if col in ("revenue", "core_violation", "runtime_ms") else "revenue"))
                ] if col != "extra_iters_or_rounds" else sub[col].values)
                row[f"{col}_mean"] = round(m, 6)
                row[f"{col}_std"] = round(sd, 6)
                row[f"{col}_ci95"] = round(ci, 6)
                row[f"{col}_boot_lo"] = round(blo, 6)
                row[f"{col}_boot_hi"] = round(bhi, 6)
            summary_rows.append(row)

    # Paired statistical significance tests across all pooled instances (N=250 per scenario)
    stat_rows: List[Dict[str, Any]] = []
    comparisons = [
        ("core_selecting", "vcg", "revenue"),
        ("core_selecting", "vcg", "core_violation"),
        ("cca", "vcg", "revenue"),
        ("regretnet", "vcg", "revenue"),
        ("regretnet", "core_selecting", "revenue"),
        ("regretnet", "core_selecting", "efficiency"),
    ]
    for scenario in SCENARIOS:
        for m_a, m_b, metric in comparisons:
            vals_a = pooled_instance_metrics[scenario][m_a][metric]
            vals_b = pooled_instance_metrics[scenario][m_b][metric]
            sig = paired_significance(vals_a, vals_b)
            stat_rows.append(
                {
                    "scenario": scenario,
                    "mechanism_a": m_a,
                    "mechanism_b": m_b,
                    "metric": metric,
                    "n_paired": len(vals_a),
                    **{k: round(v, 8) for k, v in sig.items()},
                }
            )

    pd.DataFrame(summary_rows).to_csv(REPORTS_DIR / "benchmark_summary.csv", index=False)
    df_seeds.to_csv(REPORTS_DIR / "benchmark_per_seed.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(REPORTS_DIR / "statistical_tests.csv", index=False)

    return (
        {
            "summary": summary_rows,
            "per_seed": all_seed_records,
            "statistical_tests": stat_rows,
            "cutting_plane_traces": cutting_plane_traces,
            "regretnet_training_curve": rep_training_curve,
        },
        rep_regretnet_model,
        rep_training_curve,
    )


def run_shill_bidding_audit(n_per_seed: int = 35) -> List[Dict[str, Any]]:
    """Experiment 2: Shill-bidding false-name attack audit across 5 seeds x 3 scenarios."""
    print("\n" + "=" * 72)
    print("[Exp 2] Running Shill-Bidding Vulnerability Audit (VCG vs Core vs CCA)")
    print("=" * 72)

    per_seed_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for scenario in SCENARIOS:
        for mech in ("vcg", "core_selecting", "cca"):
            seed_gains, seed_rates, seed_pay_drops = [], [], []
            for seed in SEEDS:
                gen = SpectrumMarketGenerator(
                    scenario=scenario, num_items=4, num_bidders=4, seed=seed + 9000
                )
                insts = gen.sample_batch(n_per_seed)
                gains, succs, drops = [], [], []
                for inst in insts:
                    res = evaluate_shill_bidding(inst, mechanism=mech)
                    gains.append(res.shill_gain)
                    succs.append(1.0 if res.attack_succeeded else 0.0)
                    drops.append(max(0.0, res.truthful_payment - res.shill_total_payment))
                seed_gains.append(float(np.mean(gains)))
                seed_rates.append(float(np.mean(succs) * 100.0))
                seed_pay_drops.append(float(np.mean(drops)))
                per_seed_rows.append(
                    {
                        "scenario": scenario,
                        "mechanism": mech,
                        "seed": seed,
                        "mean_shill_gain": seed_gains[-1],
                        "attack_success_rate_pct": seed_rates[-1],
                        "mean_payment_drop": seed_pay_drops[-1],
                    }
                )
            gm, gsd, gci = mean_ci95(seed_gains)
            rm, rsd, rci = mean_ci95(seed_rates)
            pm, psd, pci = mean_ci95(seed_pay_drops)
            summary_rows.append(
                {
                    "scenario": scenario,
                    "mechanism": mech,
                    "mean_shill_gain": round(gm, 6),
                    "shill_gain_ci95": round(gci, 6),
                    "attack_success_rate_pct": round(rm, 4),
                    "success_rate_ci95": round(rci, 4),
                    "mean_payment_drop": round(pm, 6),
                    "payment_drop_ci95": round(pci, 6),
                }
            )
            print(
                f"  [{scenario} | {mech:14s}] mean_gain={gm:.4f} +/- {gci:.4f} | "
                f"attack_rate={rm:.1f}% +/- {rci:.1f}%"
            )

    pd.DataFrame(summary_rows).to_csv(REPORTS_DIR / "shill_bidding_results.csv", index=False)
    return summary_rows


def run_regretnet_ablation() -> Dict[str, Any]:
    """Experiment 3: Augmented Lagrangian penalty ablation (Revenue vs Regret trade-off)."""
    print("\n" + "=" * 72)
    print("[Exp 3] Running RegretNet Augmented Lagrangian Penalty Ablation")
    print("=" * 72)

    regimes = [
        ("low_penalty", 0.15, 0.10, 1.03, 15.0),
        ("medium_penalty", 3.0, 2.0, 1.12, 100.0),
        ("high_penalty", 12.0, 8.0, 1.16, 250.0),
    ]
    ablation_seeds = SEEDS[:3]
    rows: List[Dict[str, Any]] = []
    curves: Dict[str, List[Dict[str, Any]]] = {}

    for label, rho0, lam0, rho_g, rho_max in regimes:
        revs, effs, rgts, irs = [], [], [], []
        for idx_s, seed in enumerate(ablation_seeds):
            gen = SpectrumMarketGenerator(
                scenario="local_global_synergy", num_items=4, num_bidders=4, seed=seed + 5000
            )
            test_insts = gen.sample_batch(40)
            cfg = RegretNetConfig(
                num_items=4,
                num_bidders=4,
                hidden_dim=48,
                num_train_samples=384,
                batch_size=128,
                epochs=55,
                lr=4e-3,
                rho_init=rho0,
                rho_max=rho_max,
                rho_growth=rho_g,
                lambda_init=lam0,
                lagrange_update_every=5,
                misreport_steps_train=8,
                misreport_lr_train=0.22,
                misreport_restarts_train=2,
                misreport_steps_eval=24,
                misreport_lr_eval=0.18,
                misreport_restarts_eval=4,
                use_role_embedding=True,
                seed=seed,
            )
            model, hist = train_regretnet("local_global_synergy", cfg)
            ev = evaluate_regretnet(model, test_insts, cfg)
            revs.append(ev.revenue)
            effs.append(ev.allocative_efficiency * 100.0)
            rgts.append(ev.mean_ex_post_regret)
            irs.append(ev.max_ir_violation)
            if idx_s == 0:
                curves[label] = [asdict(h) for h in hist]

        rm, _, rci = mean_ci95(revs)
        em, _, eci = mean_ci95(effs)
        gm, _, gci = mean_ci95(rgts)
        row = {
            "regime": label,
            "rho_init": rho0,
            "lambda_init": lam0,
            "revenue_mean": round(rm, 6),
            "revenue_ci95": round(rci, 6),
            "efficiency_pct_mean": round(em, 4),
            "efficiency_pct_ci95": round(eci, 4),
            "ex_post_regret_mean": round(gm, 6),
            "ex_post_regret_ci95": round(gci, 6),
            "max_ir_violation": round(float(max(irs)), 8),
        }
        rows.append(row)
        print(
            f"  [{label:14s}] rev={rm:.3f} +/- {rci:.3f} | "
            f"eff={em:.1f}% +/- {eci:.1f}% | rgt={gm:.4f} +/- {gci:.4f}"
        )

    pd.DataFrame(rows).to_csv(REPORTS_DIR / "ablation_regretnet.csv", index=False)
    return {"summary": rows, "curves": curves}


def run_marl_experiments(rep_regretnet_model: torch.nn.Module) -> Dict[str, Any]:
    """Experiment 4: Multi-Agent Strategic Bidders (PPO & EXP3) under all 4 mechanisms."""
    print("\n" + "=" * 72)
    print("[Exp 4] Running MARL Strategic Bidders Dynamics (PPO & EXP3)")
    print("=" * 72)

    rn_fn = _make_regretnet_marl_fn(rep_regretnet_model)
    marl_seeds = SEEDS[:4]
    num_episodes = 180

    summary_rows: List[Dict[str, Any]] = []
    trajectories: Dict[str, Dict[str, List[float]]] = {}

    for algo in ("ppo", "exp3"):
        mechs = ("vcg", "core_selecting", "cca", "regretnet") if algo == "ppo" else ("vcg", "core_selecting")
        for mech in mechs:
            sh_list, loc_list, glob_list, srev_list, trev_list, seff_list, teff_list = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            ep_sh_mat, ep_srev_mat, ep_seff_mat = [], [], []
            for seed in marl_seeds:
                res = run_marl_simulation(
                    scenario="local_global_synergy",
                    mechanism=mech,
                    algorithm=algo,
                    num_episodes=num_episodes,
                    seed=seed,
                    regretnet_fn=rn_fn if mech == "regretnet" else None,
                )
                sh_list.append(res.final_mean_shading)
                loc_list.append(res.final_local_shading)
                glob_list.append(res.final_global_shading)
                srev_list.append(res.final_strategic_revenue)
                trev_list.append(res.final_truthful_revenue)
                seff_list.append(res.final_strategic_efficiency * 100.0)
                teff_list.append(res.final_truthful_efficiency * 100.0)
                ep_sh_mat.append([e.mean_shading for e in res.episodes])
                ep_srev_mat.append([e.strategic_revenue for e in res.episodes])
                ep_seff_mat.append([e.strategic_efficiency * 100.0 for e in res.episodes])

            shm, _, shci = mean_ci95(sh_list)
            lm, _, _ = mean_ci95(loc_list)
            gm, _, _ = mean_ci95(glob_list)
            srm, _, srci = mean_ci95(srev_list)
            trm, _, _ = mean_ci95(trev_list)
            sem, _, seci = mean_ci95(seff_list)
            tem, _, _ = mean_ci95(teff_list)

            key = f"{algo}_{mech}"
            trajectories[key] = {
                "episodes": list(range(num_episodes)),
                "mean_shading": [round(float(x), 5) for x in np.mean(ep_sh_mat, axis=0)],
                "strategic_revenue": [round(float(x), 5) for x in np.mean(ep_srev_mat, axis=0)],
                "strategic_efficiency": [round(float(x), 5) for x in np.mean(ep_seff_mat, axis=0)],
            }
            summary_rows.append(
                {
                    "algorithm": algo,
                    "mechanism": mech,
                    "final_mean_shading": round(shm, 5),
                    "shading_ci95": round(shci, 5),
                    "final_local_shading": round(lm, 5),
                    "final_global_shading": round(gm, 5),
                    "strategic_revenue": round(srm, 5),
                    "strategic_revenue_ci95": round(srci, 5),
                    "truthful_revenue": round(trm, 5),
                    "revenue_retention_pct": round(100.0 * srm / max(trm, 1e-9), 3),
                    "strategic_efficiency_pct": round(sem, 4),
                    "strategic_efficiency_ci95": round(seci, 4),
                    "truthful_efficiency_pct": round(tem, 4),
                }
            )
            print(
                f"  [{algo.upper():4s} | {mech:14s}] alpha={shm:.3f} (loc={lm:.3f}, glob={gm:.3f}) | "
                f"strat_rev={srm:.3f} vs truth={trm:.3f} | strat_eff={sem:.1f}% vs {tem:.1f}%"
            )

    pd.DataFrame(summary_rows).to_csv(REPORTS_DIR / "marl_dynamics.csv", index=False)
    return {"summary": summary_rows, "trajectories": trajectories}


def run_stress_tests() -> Dict[str, Any]:
    """Experiment 5: Market-size scalability (MILP vs B&B) & Synergy density sweep."""
    print("\n" + "=" * 72)
    print("[Exp 5] Running Scalability & Synergy Stress Tests")
    print("=" * 72)

    size_configs = [
        (3, 4),
        (4, 4),
        (4, 6),
        (5, 6),
        (6, 6),
        (7, 8),
    ]
    scale_rows: List[Dict[str, Any]] = []

    for M, N in size_configs:
        gen = SpectrumMarketGenerator(
            scenario="local_global_synergy", num_items=M, num_bidders=N, seed=42 + M * 10 + N
        )
        insts = gen.sample_batch(20)
        milp_ms, bnb_ms, core_ms, iters, core_viols = [], [], [], [], []
        for inst in insts:
            r_milp = solve_wdp_milp(inst)
            r_bnb = solve_wdp_bnb(inst)
            assert abs(r_milp.welfare - r_bnb.welfare) <= 1e-5
            r_core = solve_core_selecting(inst, mode="nearest_vcg")
            milp_ms.append(r_milp.solve_time_ms)
            bnb_ms.append(r_bnb.solve_time_ms)
            core_ms.append(r_core.solve_time_ms)
            iters.append(r_core.iterations)
            core_viols.append(r_core.core_violation)

        mm, _, mci = mean_ci95(milp_ms)
        bm, _, bci = mean_ci95(bnb_ms)
        cm, _, cci = mean_ci95(core_ms)
        im, _, ici = mean_ci95(iters)
        scale_rows.append(
            {
                "num_items": M,
                "num_bidders": N,
                "label": f"M={M}, N={N}",
                "avg_bids_per_instance": round(float(np.mean([sum(len(b) for b in x.bids) for x in insts])), 1),
                "wdp_milp_ms": round(mm, 4),
                "wdp_milp_ci95": round(mci, 4),
                "wdp_bnb_ms": round(bm, 4),
                "wdp_bnb_ci95": round(bci, 4),
                "core_total_ms": round(cm, 4),
                "core_total_ci95": round(cci, 4),
                "core_iters_mean": round(im, 4),
                "core_iters_max": int(max(iters)),
                "max_core_violation": round(float(max(core_viols)), 9),
            }
        )
        print(
            f"  [Scale M={M}, N={N}] MILP={mm:.2f}ms | B&B={bm:.2f}ms | "
            f"Core={cm:.2f}ms (iters={im:.2f}, maxV={max(core_viols):.1e})"
        )

    # Synergy density sweep gamma in [0.0, 2.0]
    synergy_grid = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]
    synergy_rows: List[Dict[str, Any]] = []
    for gamma in synergy_grid:
        gen = SpectrumMarketGenerator(
            scenario="local_global_synergy",
            num_items=4,
            num_bidders=4,
            synergy_strength=gamma,
            seed=303 + int(gamma * 100),
        )
        insts = gen.sample_batch(40)
        vcg_revs, core_revs, vcg_viols, core_iters = [], [], [], []
        for inst in insts:
            v = solve_vcg(inst, check_core=True)
            c = solve_core_selecting(inst, mode="nearest_vcg", vcg_result=v)
            vcg_revs.append(v.revenue)
            core_revs.append(c.revenue)
            vcg_viols.append(v.core_violation)
            core_iters.append(c.iterations)
        vr, _, vrci = mean_ci95(vcg_revs)
        cr, _, crci = mean_ci95(core_revs)
        vv, _, vvci = mean_ci95(vcg_viols)
        it_m, _, it_ci = mean_ci95(core_iters)
        synergy_rows.append(
            {
                "synergy_strength": gamma,
                "vcg_revenue": round(vr, 5),
                "vcg_revenue_ci95": round(vrci, 5),
                "core_revenue": round(cr, 5),
                "core_revenue_ci95": round(crci, 5),
                "revenue_uplift_pct": round(100.0 * (cr - vr) / max(vr, 1e-9), 4),
                "vcg_core_violation": round(vv, 5),
                "vcg_core_violation_ci95": round(vvci, 5),
                "vcg_core_failure_rate_pct": round(100.0 * float(np.mean([x > 1e-5 for x in vcg_viols])), 2),
                "core_iterations": round(it_m, 4),
            }
        )
        print(
            f"  [Synergy gamma={gamma:.1f}] VCG rev={vr:.3f} (viol={vv:.3f}) | "
            f"Core rev={cr:.3f} (+{100*(cr-vr)/max(vr,1e-9):.1f}%) | iters={it_m:.2f}"
        )

    pd.DataFrame(scale_rows).to_csv(REPORTS_DIR / "stress_test_scale.csv", index=False)
    pd.DataFrame(synergy_rows).to_csv(REPORTS_DIR / "stress_test_synergy.csv", index=False)
    return {"scalability": scale_rows, "synergy_sweep": synergy_rows}


def main() -> None:
    t_total = time.perf_counter()
    benchmark_data, rep_model, _ = run_benchmark_experiments(
        n_test_per_seed=40, n_regret_audit_per_seed=10
    )
    shill_data = run_shill_bidding_audit(n_per_seed=30)
    ablation_data = run_regretnet_ablation()
    marl_data = run_marl_experiments(rep_model)
    stress_data = run_stress_tests()

    master_payload = {
        "metadata": {
            "seeds": SEEDS,
            "scenarios": SCENARIOS,
            "total_runtime_sec": round(time.perf_counter() - t_total, 2),
        },
        "benchmark": benchmark_data,
        "shill_bidding": shill_data,
        "ablation_regretnet": ablation_data,
        "marl": marl_data,
        "stress_tests": stress_data,
    }
    out_json = REPORTS_DIR / "benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(master_payload, f, indent=2)

    print("\n" + "=" * 72)
    print(f"ALL EXPERIMENTS COMPLETE in {time.perf_counter() - t_total:.1f}s")
    print(f"Master JSON saved to: {out_json}")
    print("=" * 72)


if __name__ == "__main__":
    main()
