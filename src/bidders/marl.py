"""Multi-Agent Reinforcement Learning (MARL) Strategic Bidders.

Implements two complementary adaptive bidder learners interacting repeatedly
under any combinatorial auction mechanism (VCG, Core-Selecting, CCA, RegretNet):
  1. ``Exp3ShadingBidder``: No-Regret adversarial bandit learner (EXP3) over a
     discrete grid of bid-shading multipliers.
  2. ``PPOShadingBidder``: Contextual PyTorch PPO policy-gradient agent mapping
     private valuation summary features to continuous bid-shading actions.

Used to study strategic equilibrium convergence, bid shading dynamics, and
equilibrium Seller Revenue & Allocative Efficiency under strategic learning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.env.spectrum_market import AuctionInstance, SpectrumMarketGenerator
from src.mechanisms.cca import run_cca
from src.mechanisms.core_selecting import solve_core_selecting
from src.mechanisms.vcg import solve_vcg
from src.mechanisms.wdp import solve_wdp_milp


def _extract_bidder_features(instance: AuctionInstance, bidder_idx: int) -> np.ndarray:
    """Compact private valuation state vector for contextual MARL bidding."""
    M = instance.num_items
    bdict = instance.bids[bidder_idx]
    if not bdict:
        return np.zeros(4, dtype=np.float32)
    grand_mask = (1 << M) - 1
    max_val = max(bdict.values())
    grand_val = bdict.get(grand_mask, 0.0)
    singleton_sum = sum(bdict.get(1 << m, 0.0) for m in range(M))
    synergy_ratio = grand_val / max(singleton_sum, 1e-6)
    return np.array(
        [
            max_val / 15.0,
            grand_val / 15.0,
            singleton_sum / 15.0,
            min(synergy_ratio, 4.0) / 4.0,
        ],
        dtype=np.float32,
    )


class Exp3ShadingBidder:
    """No-Regret EXP3 multi-armed bandit bidder choosing bid-shading factors."""

    def __init__(
        self,
        actions: Sequence[float] = (0.50, 0.65, 0.78, 0.88, 0.95, 1.00, 1.08),
        gamma: float = 0.08,
        reward_scale: float = 8.0,
        seed: int = 0,
    ) -> None:
        self.actions = np.array(actions, dtype=np.float64)
        self.k = len(self.actions)
        self.gamma = float(gamma)
        self.reward_scale = float(reward_scale)
        self.weights = np.ones(self.k, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self._last_idx = 0
        self._last_prob = 1.0 / self.k

    def action_probs(self) -> np.ndarray:
        w_sum = np.sum(self.weights)
        return (1.0 - self.gamma) * (self.weights / w_sum) + self.gamma / self.k

    def act(self, features: np.ndarray) -> float:
        del features
        probs = self.action_probs()
        idx = int(self.rng.choice(self.k, p=probs))
        self._last_idx = idx
        self._last_prob = float(probs[idx])
        return float(self.actions[idx])

    def observe(self, reward: float) -> None:
        r_norm = float(np.clip(reward / self.reward_scale, -0.5, 1.5))
        est_r = r_norm / max(self._last_prob, 1e-6)
        eta = self.gamma / self.k
        # Log-space stabilized multiplicative update
        log_w = np.log(np.maximum(self.weights, 1e-300))
        log_w[self._last_idx] += eta * est_r
        log_w -= np.max(log_w)
        self.weights = np.exp(log_w)


class _ActorCriticNet(nn.Module):
    """Lightweight actor-critic MLP outputting Gaussian mean shading factor."""

    def __init__(self, obs_dim: int = 4, hidden_dim: int = 32) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_dim, 1)
        self.value_head = nn.Linear(hidden_dim, 1)
        # Initialize mean shading near 0.90 (neutral slightly conservative prior)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.constant_(self.mean_head.bias, 0.90)
        self.log_std = nn.Parameter(torch.tensor([-1.8], dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.shared(obs)
        # Bound mean in [0.40, 1.15] via scaled sigmoid centered around 0.9
        raw = self.mean_head(h).squeeze(-1)
        mean = 0.40 + 0.75 * torch.sigmoid((raw - 0.775) * 2.0)
        std = torch.exp(torch.clamp(self.log_std, -3.2, -0.8)).expand_as(mean)
        val = self.value_head(h).squeeze(-1)
        return mean, std, val


class PPOShadingBidder:
    """Contextual PPO policy-gradient bidder learning optimal bid shading."""

    def __init__(
        self,
        obs_dim: int = 4,
        lr: float = 4e-3,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        batch_size: int = 16,
        ppo_epochs: int = 4,
        seed: int = 0,
    ) -> None:
        torch.manual_seed(seed)
        self.net = _ActorCriticNet(obs_dim=obs_dim)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs
        self.buffer: List[Tuple[np.ndarray, float, float, float, float]] = []
        self._pending: Optional[Tuple[np.ndarray, float, float, float]] = None

    def act(self, features: np.ndarray) -> float:
        obs_t = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            mean, std, val = self.net(obs_t)
            dist = torch.distributions.Normal(mean, std)
            raw_action = dist.sample()
            log_prob = dist.log_prob(raw_action)
            action = float(torch.clamp(raw_action, 0.35, 1.15).item())
            self._pending = (
                features.copy(),
                float(raw_action.item()),
                float(log_prob.item()),
                float(val.item()),
            )
        return action

    def observe(self, reward: float) -> None:
        if self._pending is None:
            return
        feat, raw_a, lp, val = self._pending
        self.buffer.append((feat, raw_a, lp, val, float(reward)))
        self._pending = None
        if len(self.buffer) >= self.batch_size:
            self._update()

    def _update(self) -> None:
        obs = torch.tensor(np.array([b[0] for b in self.buffer]), dtype=torch.float32)
        actions = torch.tensor([b[1] for b in self.buffer], dtype=torch.float32)
        old_lp = torch.tensor([b[2] for b in self.buffer], dtype=torch.float32)
        old_val = torch.tensor([b[3] for b in self.buffer], dtype=torch.float32)
        rewards = torch.tensor([b[4] for b in self.buffer], dtype=torch.float32)

        adv = rewards - old_val
        if adv.std() > 1e-6:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        for _ in range(self.ppo_epochs):
            mean, std, val = self.net(obs)
            dist = torch.distributions.Normal(mean, std)
            new_lp = dist.log_prob(actions)
            ratio = torch.exp(torch.clamp(new_lp - old_lp, -5.0, 5.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * F.mse_loss(val, rewards)
            entropy = dist.entropy().mean()
            loss = policy_loss + value_loss - self.entropy_coef * entropy
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optimizer.step()

        self.buffer.clear()


@dataclass
class MARLEpisodeRecord:
    """Metrics recorded at one episode of the MARL strategic auction simulation."""

    episode: int
    mean_shading: float
    local_shading: float
    global_shading: float
    strategic_revenue: float
    truthful_revenue: float
    strategic_efficiency: float
    truthful_efficiency: float
    mean_utility: float


@dataclass
class MARLSimulationResult:
    """Aggregated outcome of a multi-agent strategic bidding simulation."""

    mechanism: str
    algorithm: str
    scenario: str
    seed: int
    episodes: List[MARLEpisodeRecord] = field(default_factory=list)
    final_mean_shading: float = 1.0
    final_local_shading: float = 1.0
    final_global_shading: float = 1.0
    final_strategic_revenue: float = 0.0
    final_truthful_revenue: float = 0.0
    final_strategic_efficiency: float = 1.0
    final_truthful_efficiency: float = 1.0


def _evaluate_mechanism_for_marl(
    bid_inst: AuctionInstance,
    true_inst: AuctionInstance,
    mechanism: str,
    regretnet_fn: Optional[
        Callable[[AuctionInstance, AuctionInstance], Tuple[float, float, List[float]]]
    ] = None,
) -> Tuple[float, float, List[float]]:
    """Run mechanism on ``bid_inst`` and evaluate true welfare, revenue, utilities.

    Returns:
        ``(true_welfare, revenue, true_bidder_utilities)``
    """
    N = true_inst.num_bidders
    if mechanism == "regretnet":
        if regretnet_fn is None:
            raise ValueError("regretnet_fn must be provided when mechanism='regretnet'")
        return regretnet_fn(bid_inst, true_inst)

    if mechanism == "vcg":
        res = solve_vcg(bid_inst, check_core=False)
        alloc, pays = res.allocation, res.payments
    elif mechanism == "core_selecting":
        res = solve_core_selecting(bid_inst, mode="nearest_vcg")
        alloc, pays = res.allocation, res.payments
    elif mechanism == "cca":
        res = run_cca(bid_inst, true_instance=true_inst)
        alloc, pays = res.allocation, res.payments
    else:
        raise ValueError(f"Unsupported mechanism '{mechanism}'")

    true_vals = [true_inst.valuation(i, alloc[i]) for i in range(N)]
    true_welfare = float(sum(true_vals))
    revenue = float(sum(pays))
    utilities = [float(true_vals[i] - pays[i]) for i in range(N)]
    return true_welfare, revenue, utilities


def run_marl_simulation(
    scenario: str,
    mechanism: str,
    algorithm: str = "ppo",
    num_episodes: int = 240,
    num_items: int = 4,
    num_bidders: int = 4,
    seed: int = 42,
    regretnet_fn: Optional[
        Callable[[AuctionInstance, AuctionInstance], Tuple[float, float, List[float]]]
    ] = None,
) -> MARLSimulationResult:
    """Run N independent MARL strategic bidders repeatedly under a mechanism."""
    gen = SpectrumMarketGenerator(
        scenario=scenario,
        num_items=num_items,
        num_bidders=num_bidders,
        seed=seed + 777,
    )

    if algorithm == "ppo":
        agents = [PPOShadingBidder(seed=seed * 31 + i) for i in range(num_bidders)]
    elif algorithm == "exp3":
        agents = [Exp3ShadingBidder(seed=seed * 31 + i) for i in range(num_bidders)]
    else:
        raise ValueError(f"Unknown MARL algorithm '{algorithm}'")

    records: List[MARLEpisodeRecord] = []

    for ep in range(num_episodes):
        true_inst = gen.sample_instance()
        opt_wdp = solve_wdp_milp(true_inst)
        opt_welfare = max(opt_wdp.welfare, 1e-12)

        # Each agent privately observes its valuation features and selects shading alpha_i
        alphas: List[float] = []
        shaded_bids: List[Dict[int, float]] = []
        for i in range(num_bidders):
            feat = _extract_bidder_features(true_inst, i)
            alpha_i = agents[i].act(feat)
            alphas.append(alpha_i)
            shaded_bids.append(
                {
                    m: max(0.0, float(v) * alpha_i)
                    for m, v in true_inst.bids[i].items()
                    if float(v) * alpha_i > 1e-12
                }
            )

        bid_inst = true_inst.with_modified_bids(shaded_bids)
        s_welfare, s_rev, s_utils = _evaluate_mechanism_for_marl(
            bid_inst, true_inst, mechanism, regretnet_fn=regretnet_fn
        )
        t_welfare, t_rev, _ = _evaluate_mechanism_for_marl(
            true_inst, true_inst, mechanism, regretnet_fn=regretnet_fn
        )

        # Deliver realized true utility reward to each MARL agent
        for i in range(num_bidders):
            agents[i].observe(s_utils[i])

        # Group shading by local vs global role (fallback: first N-1 vs last)
        local_idx = [
            i for i, r in enumerate(true_inst.bidder_roles) if "global" not in r
        ]
        global_idx = [
            i for i, r in enumerate(true_inst.bidder_roles) if "global" in r
        ]
        local_sh = float(np.mean([alphas[i] for i in local_idx])) if local_idx else float(np.mean(alphas))
        global_sh = float(np.mean([alphas[i] for i in global_idx])) if global_idx else float(alphas[-1])

        records.append(
            MARLEpisodeRecord(
                episode=ep,
                mean_shading=float(np.mean(alphas)),
                local_shading=local_sh,
                global_shading=global_sh,
                strategic_revenue=float(s_rev),
                truthful_revenue=float(t_rev),
                strategic_efficiency=float(s_welfare / opt_welfare),
                truthful_efficiency=float(t_welfare / opt_welfare),
                mean_utility=float(np.mean(s_utils)),
            )
        )

    # Summarize final equilibrium over last 25% of episodes
    tail = records[max(0, int(0.75 * len(records))) :]
    return MARLSimulationResult(
        mechanism=mechanism,
        algorithm=algorithm,
        scenario=scenario,
        seed=seed,
        episodes=records,
        final_mean_shading=float(np.mean([r.mean_shading for r in tail])),
        final_local_shading=float(np.mean([r.local_shading for r in tail])),
        final_global_shading=float(np.mean([r.global_shading for r in tail])),
        final_strategic_revenue=float(np.mean([r.strategic_revenue for r in tail])),
        final_truthful_revenue=float(np.mean([r.truthful_revenue for r in tail])),
        final_strategic_efficiency=float(np.mean([r.strategic_efficiency for r in tail])),
        final_truthful_efficiency=float(np.mean([r.truthful_efficiency for r in tail])),
    )
