"""Augmented Lagrangian Trainer & Adversarial Ex-Post Regret Estimator.

Trains ``EquivariantCombinatorialRegretNet`` to maximize expected seller
revenue subject to ex-post regret -> 0 using:
  - Inner Loop: Multi-restart Projected Gradient Ascent (PGD) over each
    bidder's misreport space b'_i >= 0 to find maximum utility gain.
  - Outer Loop: Augmented Lagrangian loss
        L(theta) = -E[sum_i p_i] + sum_i lambda_i * rgt_i + 0.5 * rho * sum_i rgt_i^2
    with scheduled Lagrange multiplier updates and quadratic penalty growth.
  - Rigorous Evaluation: Stronger adversarial PGD + explicit uniform bid-shading
    grid check, plus exact comparison against WDP optimal welfare and core cuts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import time
import numpy as np
import torch

from src.env.spectrum_market import AuctionInstance, SpectrumMarketGenerator
from src.mechanisms.vcg import compute_core_violation
from src.mechanisms.wdp import solve_wdp_milp
from .regretnet import EquivariantCombinatorialRegretNet


@dataclass
class RegretNetConfig:
    """Hyperparameters for Augmented Lagrangian RegretNet training."""

    num_items: int = 4
    num_bidders: int = 4
    hidden_dim: int = 64
    num_train_samples: int = 768
    batch_size: int = 128
    epochs: int = 70
    lr: float = 3e-3
    rho_init: float = 2.0
    rho_max: float = 80.0
    rho_growth: float = 1.08
    lambda_init: float = 1.0
    lagrange_update_every: int = 5
    # Inner adversarial PGD during training
    misreport_steps_train: int = 12
    misreport_lr_train: float = 0.25
    misreport_restarts_train: int = 2
    # Stronger adversarial audit during evaluation
    misreport_steps_eval: int = 35
    misreport_lr_eval: float = 0.20
    misreport_restarts_eval: int = 6
    use_role_embedding: bool = True
    seed: int = 42


@dataclass
class EpochMetrics:
    """Training diagnostics logged per epoch."""

    epoch: int
    revenue: float
    mean_regret: float
    max_regret: float
    loss: float
    rho: float
    mean_lambda: float
    elapsed_sec: float


@dataclass
class RegretNetEvalSummary:
    """Held-out evaluation metrics for a trained RegretNet mechanism."""

    revenue: float
    allocative_efficiency: float
    mean_ex_post_regret: float
    max_ex_post_regret: float
    max_ir_violation: float
    core_violation: float
    eval_time_ms_per_instance: float
    per_instance_revenue: List[float] = field(default_factory=list)
    per_instance_efficiency: List[float] = field(default_factory=list)
    per_instance_regret: List[float] = field(default_factory=list)
    per_instance_core_violation: List[float] = field(default_factory=list)


def compute_adversarial_regret(
    model: EquivariantCombinatorialRegretNet,
    true_vals: torch.Tensor,
    num_steps: int = 15,
    step_lr: float = 0.25,
    num_restarts: int = 2,
    include_shading_grid: bool = False,
    create_graph: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Estimate ex-post regret per bidder via multi-restart PGD on misreports.

    Args:
        model: Differentiable auction mechanism.
        true_vals: True valuation tensor of shape ``(B, N, K)``.
        num_steps: Number of inner projected gradient ascent steps.
        step_lr: Step size for misreport optimization.
        num_restarts: Independent initializations per bidder (includes shading
            starts plus noisy perturbations).
        include_shading_grid: If True (evaluation mode), also checks a deterministic
            grid of uniform bid-shading factors alpha in [0.0, 1.3] to guarantee
            our reported regret never underestimates simple shading deviations.
        create_graph: Whether to keep gradients through the final misreport utility
            (True during model parameter training; False during evaluation).

    Returns:
        ``(regret_per_bidder, truthful_alloc, truthful_pay)`` where
        ``regret_per_bidder`` has shape ``(B, N)``.
    """
    B, N, K = true_vals.shape
    device = true_vals.device
    v_max = float(true_vals.max().item()) * 1.5 + 1.0

    # Truthful baseline forward pass
    alloc_t, pay_t = model(true_vals)
    util_t = (alloc_t * true_vals).sum(dim=-1) - pay_t  # (B, N)

    # Freeze model weights temporarily during inner misreport ascent
    orig_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    best_misreport = true_vals.detach().clone()  # (B, N, K) best misreport for each i
    best_gain_val = torch.zeros((B, N), device=device)

    # Vectorized multi-restart PGD across all N bidders simultaneously using autograd.grad
    # (avoids per-bidder Python loops and optimizer allocation overhead)
    R = num_restarts
    inits_all = []
    for r in range(R):
        if r == 0:
            init_r = 0.75 * true_vals.detach()
        elif r == 1:
            noise = torch.empty_like(true_vals).uniform_(0.45, 1.15)
            init_r = true_vals.detach() * noise
        else:
            scale = torch.empty((B, N, 1), device=device).uniform_(0.25, 1.25)
            jitter = torch.randn_like(true_vals) * (0.12 * true_vals.detach() + 0.05)
            init_r = torch.clamp(true_vals.detach() * scale + jitter, 0.0, v_max)
        inits_all.append(init_r)

    # Shape: (R, N, B, K) -> flatten to (R*N*B, K) for one batched forward pass per PGD step!
    # Wait: each (r, i, b) modifies ONLY bidder i in instance b.
    # Base tensor: (R, N, B, N, K) -> (R*N*B, N, K)
    eye_mask = torch.eye(N, device=device, dtype=true_vals.dtype).view(1, N, 1, N, 1)
    base_5d = true_vals.detach().view(1, 1, B, N, K).expand(R, N, B, N, K)
    # mis_4d: (R, N, B, K) holds bidder i's misreport under restart r for instance b
    mis_4d = torch.stack(inits_all, dim=0).permute(0, 2, 1, 3).contiguous().clone().detach()
    mis_4d.requires_grad_(True)

    v_target = true_vals.detach().permute(1, 0, 2).unsqueeze(0).expand(R, N, B, K)  # (R, N, B, K)
    batch_total = R * N * B
    idx_i = torch.arange(N, device=device).view(1, N, 1).expand(R, N, B).reshape(-1)
    idx_row = torch.arange(batch_total, device=device)

    vel = torch.zeros_like(mis_4d)
    for step_idx in range(num_steps):
        mis_5d = mis_4d.unsqueeze(3)  # (R, N, B, 1, K)
        bids_mod = (base_5d * (1.0 - eye_mask) + mis_5d * eye_mask).reshape(batch_total, N, K)
        a_m, p_m = model(bids_mod)
        a_sel = a_m[idx_row, idx_i, :].view(R, N, B, K)
        p_sel = p_m[idx_row, idx_i].view(R, N, B)
        u_m = (a_sel * v_target).sum(dim=-1) - p_sel  # (R, N, B)
        (grad_mis,) = torch.autograd.grad(u_m.sum(), mis_4d, only_inputs=True)
        lr_t = step_lr * (0.88 ** (step_idx // 3))
        with torch.no_grad():
            g_norm = grad_mis.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            step_vec = grad_mis / (g_norm + 0.25)
            vel = 0.45 * vel + step_vec
            mis_4d.add_(lr_t * vel)
            mis_4d.clamp_(0.0, v_max)

    with torch.no_grad():
        mis_5d = mis_4d.unsqueeze(3)
        bids_mod = (base_5d * (1.0 - eye_mask) + mis_5d * eye_mask).reshape(batch_total, N, K)
        a_m, p_m = model(bids_mod)
        a_sel = a_m[idx_row, idx_i, :].view(R, N, B, K)
        p_sel = p_m[idx_row, idx_i].view(R, N, B)
        u_m = (a_sel * v_target).sum(dim=-1) - p_sel  # (R, N, B)
        best_r_val, best_r_idx = u_m.max(dim=0)  # (N, B)
        # Gather best misreport per (i, b): (N, B, K) -> transpose to (B, N, K)
        gather_idx = best_r_idx.unsqueeze(0).unsqueeze(-1).expand(1, N, B, K)
        best_mis_nbk = mis_4d.gather(0, gather_idx).squeeze(0)  # (N, B, K)
        best_misreport = best_mis_nbk.permute(1, 0, 2).contiguous()  # (B, N, K)
        best_gain_val = best_r_val.t() - util_t.detach()  # (B, N)

        if include_shading_grid:
            for alpha in (0.0, 0.25, 0.45, 0.60, 0.72, 0.85, 0.93, 1.08, 1.25):
                cand_4d = torch.clamp(v_target[:1] * alpha, 0.0, v_max)  # (1, N, B, K)
                b_cand = (
                    base_5d[:1] * (1.0 - eye_mask) + cand_4d.unsqueeze(3) * eye_mask
                ).reshape(N * B, N, K)
                a_c, p_c = model(b_cand)
                idx_row_1 = torch.arange(N * B, device=device)
                idx_i_1 = torch.arange(N, device=device).view(N, 1).expand(N, B).reshape(-1)
                a_cs = a_c[idx_row_1, idx_i_1, :].view(N, B, K)
                p_cs = p_c[idx_row_1, idx_i_1].view(N, B)
                u_c = (a_cs * v_target[0]).sum(dim=-1) - p_cs  # (N, B)
                g_c = u_c.t() - util_t.detach()  # (B, N)
                better = g_c > best_gain_val
                best_gain_val = torch.where(better, g_c, best_gain_val)
                cand_bnk = cand_4d[0].permute(1, 0, 2)
                best_misreport = torch.where(
                    better.unsqueeze(-1), cand_bnk, best_misreport
                )

    # Restore model requires_grad flags
    for p, flag in zip(model.parameters(), orig_req):
        p.requires_grad_(flag)

    if not create_graph:
        return torch.clamp(best_gain_val, min=0.0), alloc_t, pay_t

    # Single vectorized forward pass for adversarial utility WITH gradients wrt model weights
    eye_4d = torch.eye(N, device=device, dtype=true_vals.dtype).view(N, 1, N, 1)
    base_4d = true_vals.unsqueeze(0).expand(N, B, N, K)
    mis_adv_4d = best_misreport.detach().permute(1, 0, 2).unsqueeze(2)  # (N, B, 1, K)
    bids_adv_all = (base_4d * (1.0 - eye_4d) + mis_adv_4d * eye_4d).reshape(N * B, N, K)
    a_adv, p_adv = model(bids_adv_all)
    idx_row_1 = torch.arange(N * B, device=device)
    idx_i_1 = torch.arange(N, device=device).view(N, 1).expand(N, B).reshape(-1)
    a_adv_sel = a_adv[idx_row_1, idx_i_1, :].view(N, B, K).permute(1, 0, 2)  # (B, N, K)
    p_adv_sel = p_adv[idx_row_1, idx_i_1].view(N, B).t()  # (B, N)
    u_adv = (a_adv_sel * true_vals).sum(dim=-1) - p_adv_sel
    regret_tensor = torch.relu(u_adv - util_t)
    return regret_tensor, alloc_t, pay_t


def train_regretnet(
    scenario: str,
    config: RegretNetConfig,
) -> Tuple[EquivariantCombinatorialRegretNet, List[EpochMetrics]]:
    """Train EquivariantCombinatorialRegretNet with Augmented Lagrangian."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    # Sample independent training dataset from economic market generator
    gen = SpectrumMarketGenerator(
        scenario=scenario,
        num_items=config.num_items,
        num_bidders=config.num_bidders,
        seed=config.seed * 13 + 7,
    )
    train_data = torch.from_numpy(gen.sample_dense_tensor(config.num_train_samples))
    bid_scale = float(np.percentile(train_data.numpy(), 95)) + 1e-6

    model = EquivariantCombinatorialRegretNet(
        num_bidders=config.num_bidders,
        num_items=config.num_items,
        hidden_dim=config.hidden_dim,
        bid_scale=bid_scale,
        use_role_embedding=config.use_role_embedding,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    lambdas = torch.full(
        (config.num_bidders,), float(config.lambda_init), dtype=torch.float32
    )
    rho = float(config.rho_init)

    history: List[EpochMetrics] = []
    t_start = time.perf_counter()
    num_samples = train_data.shape[0]

    for epoch in range(1, config.epochs + 1):
        perm = torch.randperm(num_samples)
        ep_revs: List[float] = []
        ep_rgts: List[torch.Tensor] = []
        ep_losses: List[float] = []

        for start in range(0, num_samples, config.batch_size):
            batch = train_data[perm[start : start + config.batch_size]]
            regret_bn, _, pay_bn = compute_adversarial_regret(
                model,
                batch,
                num_steps=config.misreport_steps_train,
                step_lr=config.misreport_lr_train,
                num_restarts=config.misreport_restarts_train,
                include_shading_grid=False,
                create_graph=True,
            )

            rev = pay_bn.sum(dim=-1).mean()
            mean_rgt_per_bidder = regret_bn.mean(dim=0)  # (N,)

            # Augmented Lagrangian objective: minimize -Revenue + lambda*rgt + 0.5*rho*rgt^2
            lagrange_term = (lambdas * mean_rgt_per_bidder).sum()
            quad_term = 0.5 * rho * (mean_rgt_per_bidder ** 2).sum()
            loss = -rev + lagrange_term + quad_term

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_revs.append(float(rev.item()))
            ep_rgts.append(mean_rgt_per_bidder.detach())
            ep_losses.append(float(loss.item()))

        epoch_rgt_vec = torch.stack(ep_rgts, dim=0).mean(dim=0)  # (N,)
        mean_rgt = float(epoch_rgt_vec.mean().item())
        max_rgt = float(epoch_rgt_vec.max().item())

        # Outer Augmented Lagrangian dual ascent step
        if epoch % config.lagrange_update_every == 0:
            lambdas = lambdas + rho * epoch_rgt_vec
            rho = min(config.rho_max, rho * config.rho_growth)

        history.append(
            EpochMetrics(
                epoch=epoch,
                revenue=float(np.mean(ep_revs)),
                mean_regret=mean_rgt,
                max_regret=max_rgt,
                loss=float(np.mean(ep_losses)),
                rho=float(rho),
                mean_lambda=float(lambdas.mean().item()),
                elapsed_sec=float(time.perf_counter() - t_start),
            )
        )

    return model, history


def evaluate_regretnet(
    model: EquivariantCombinatorialRegretNet,
    test_instances: List[AuctionInstance],
    config: RegretNetConfig,
    opt_welfares: List[float] | None = None,
) -> RegretNetEvalSummary:
    """Rigorously evaluate a trained RegretNet on held-out AuctionInstances."""
    model.eval()
    t0 = time.perf_counter()
    dense = np.stack([inst.to_dense_matrix() for inst in test_instances], axis=0).astype(
        np.float32
    )
    vals_t = torch.from_numpy(dense)

    # Rigorous adversarial regret audit (multi-restart PGD + shading grid)
    regret_bn, alloc_t, pay_t = compute_adversarial_regret(
        model,
        vals_t,
        num_steps=config.misreport_steps_eval,
        step_lr=config.misreport_lr_eval,
        num_restarts=config.misreport_restarts_eval,
        include_shading_grid=True,
        create_graph=False,
    )

    alloc_np = alloc_t.detach().numpy()  # (L, N, K)
    pay_np = pay_t.detach().numpy()  # (L, N)
    rgt_np = regret_bn.detach().numpy()  # (L, N)

    exp_vals = (alloc_np * dense).sum(axis=-1)  # (L, N)
    utils_np = exp_vals - pay_np
    max_ir_viol = float(max(0.0, -np.min(utils_np)))

    per_rev: List[float] = []
    per_eff: List[float] = []
    per_rgt: List[float] = []
    per_core: List[float] = []

    # Measure core violation of expected outcome by comparing coalition values W(C)
    # against sum_i p_i + sum_{i in C} u_i (exact generalized expected core check)
    for idx, inst in enumerate(test_instances):
        rev_i = float(np.sum(pay_np[idx]))
        welf_i = float(np.sum(exp_vals[idx]))
        opt_w = (
            float(opt_welfares[idx])
            if opt_welfares is not None
            else solve_wdp_milp(inst).welfare
        )
        eff_i = welf_i / opt_w if opt_w > 1e-12 else 1.0

        # Generalized core violation for expected payoffs:
        # max_C (W(C) - sum_{i in C} u_i - sum_i p_i)_+
        offsets = {i: max(0.0, float(utils_np[idx, i])) for i in range(inst.num_bidders)}
        sep_wdp = solve_wdp_milp(inst, bid_offsets=offsets)
        coal = sep_wdp.winners
        coal_w = sum(inst.valuation(i, sep_wdp.allocation[i]) for i in coal)
        coal_u = sum(offsets[i] for i in coal)
        core_v = float(max(0.0, coal_w - coal_u - rev_i))

        per_rev.append(rev_i)
        per_eff.append(float(eff_i))
        per_rgt.append(float(np.mean(rgt_np[idx])))
        per_core.append(core_v)

    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(test_instances))
    return RegretNetEvalSummary(
        revenue=float(np.mean(per_rev)),
        allocative_efficiency=float(np.mean(per_eff)),
        mean_ex_post_regret=float(np.mean(per_rgt)),
        max_ex_post_regret=float(np.max(rgt_np)),
        max_ir_violation=max_ir_viol,
        core_violation=float(np.mean(per_core)),
        eval_time_ms_per_instance=float(dt_ms),
        per_instance_revenue=per_rev,
        per_instance_efficiency=per_eff,
        per_instance_regret=per_rgt,
        per_instance_core_violation=per_core,
    )
