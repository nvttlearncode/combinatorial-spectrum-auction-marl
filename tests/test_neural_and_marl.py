"""Pytest verification of RegretNet structural guarantees & MARL pipeline."""

from __future__ import annotations

import numpy as np
import torch

from src.env.spectrum_market import SpectrumMarketGenerator
from src.neural.regretnet import EquivariantCombinatorialRegretNet
from src.neural.trainer import RegretNetConfig, evaluate_regretnet, train_regretnet
from src.bidders.marl import run_marl_simulation


def test_regretnet_exact_feasibility_and_structural_ir() -> None:
    """Verify RegretNet enforces exact combinatorial feasibility & IR >= 0 by design."""
    torch.manual_seed(7)
    N, M = 4, 4
    K = (1 << M) - 1
    model = EquivariantCombinatorialRegretNet(
        num_bidders=N, num_items=M, hidden_dim=32, bid_scale=10.0, use_role_embedding=False
    )

    gen = SpectrumMarketGenerator("local_global_synergy", num_items=M, num_bidders=N, seed=11)
    bids = torch.from_numpy(gen.sample_dense_tensor(32))
    alloc_probs, payments = model(bids)

    assert alloc_probs.shape == (32, N, K)
    assert payments.shape == (32, N)

    # 1. Non-negativity
    assert float(alloc_probs.min().item()) >= -1e-7
    assert float(payments.min().item()) >= -1e-7

    # 2. XOR feasibility: sum_k g_{i,k} <= 1 for every bidder
    bidder_totals = alloc_probs.sum(dim=-1)
    assert float(bidder_totals.max().item()) <= 1.0 + 1e-5

    # 3. Item supply feasibility: sum_{i, k: m in S_k} g_{i,k} <= 1 for every license m
    for m in range(M):
        item_mask = torch.tensor(
            [1.0 if ((mask >> m) & 1) else 0.0 for mask in range(1, K + 1)],
            dtype=torch.float32,
        )
        item_alloc = (alloc_probs * item_mask.view(1, 1, K)).sum(dim=(1, 2))
        assert float(item_alloc.max().item()) <= 1.0 + 1e-5

    # 4. Exact structural Individual Rationality: u_i = sum_k g_{i,k} v_{i,k} - p_i >= 0
    exp_val = (alloc_probs * bids).sum(dim=-1)
    utilities = exp_val - payments
    assert float(utilities.min().item()) >= -1e-6


def test_regretnet_permutation_equivariance() -> None:
    """When use_role_embedding=False, permuting bidders permutes outputs identically."""
    torch.manual_seed(19)
    N, M = 4, 4
    model = EquivariantCombinatorialRegretNet(
        num_bidders=N, num_items=M, hidden_dim=32, use_role_embedding=False
    )
    model.eval()
    bids = torch.rand(8, N, (1 << M) - 1) * 8.0
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)

    a1, p1 = model(bids)
    a2, p2 = model(bids[:, perm, :])

    assert torch.allclose(a2, a1[:, perm, :], atol=1e-5)
    assert torch.allclose(p2, p1[:, perm], atol=1e-5)


def test_regretnet_training_and_eval_smoke() -> None:
    """End-to-end RegretNet Augmented Lagrangian training & evaluation smoke test."""
    cfg = RegretNetConfig(
        num_items=4,
        num_bidders=4,
        hidden_dim=32,
        num_train_samples=64,
        batch_size=32,
        epochs=4,
        misreport_steps_train=4,
        misreport_restarts_train=1,
        misreport_steps_eval=6,
        misreport_restarts_eval=2,
        seed=42,
    )
    model, history = train_regretnet("local_global_synergy", cfg)
    assert len(history) == 4
    assert all(np.isfinite(ep.revenue) and np.isfinite(ep.mean_regret) for ep in history)

    gen = SpectrumMarketGenerator("local_global_synergy", num_items=4, num_bidders=4, seed=999)
    test_insts = gen.sample_batch(8)
    summary = evaluate_regretnet(model, test_insts, cfg)
    assert summary.max_ir_violation <= 1e-5
    assert 0.0 <= summary.allocative_efficiency <= 1.0 + 1e-5
    assert summary.revenue >= 0.0
    assert summary.mean_ex_post_regret >= 0.0


def test_marl_strategic_bidders_end_to_end() -> None:
    """Verify both PPO and EXP3 MARL bidders run cleanly on VCG and Core-Selecting."""
    for algo in ("ppo", "exp3"):
        for mech in ("vcg", "core_selecting"):
            res = run_marl_simulation(
                scenario="local_global_synergy",
                mechanism=mech,
                algorithm=algo,
                num_episodes=24,
                seed=42,
            )
            assert len(res.episodes) == 24
            assert 0.3 <= res.final_mean_shading <= 1.2
            assert 0.0 <= res.final_strategic_efficiency <= 1.0 + 1e-6
            assert res.final_strategic_revenue >= 0.0
