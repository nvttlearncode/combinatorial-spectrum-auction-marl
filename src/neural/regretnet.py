"""Equivariant Combinatorial RegretNet (PyTorch).

Differentiable combinatorial spectrum auction mechanism inspired by
Duetting et al. (ICML 2019 / JACM 2024) with three structural guarantees:
  1. **Exact Combinatorial Feasibility**: Outputs a probability distribution
     over all ``(N + 1)^M`` exact deterministic combinatorial allocations via
     a virtual-welfare equivariant scoring head, ensuring every expected
     bundle allocation ``g_{i,k}(b)`` lies strictly in the integer allocation
     polytope (zero item over-allocation, zero XOR violations).
  2. **Structural Ex-Post Individual Rationality (IR >= 0)**: Payment for
     bidder ``i`` is parameterized as
         p_i(b) = sigmoid(pay_logit_i(b)) * sum_k g_{i,k}(b) * b_{i,k}
     so whenever bidder ``i`` bids truthfully (b_i = v_i), their expected
     utility u_i = (1 - p_frac_i) * sum_k g_{i,k}(b) * v_{i,k} >= 0
     identically for all inputs and all network parameters.
  3. **Permutation Equivariance (with optional role conditioning)**: Shared
     DeepSets-style bidder encoder exchanges global mean/max pool messages
     across bidders.
"""

from __future__ import annotations

from typing import Tuple
import itertools
import numpy as np
import torch
import torch.nn as nn


def build_allocation_incidence(num_bidders: int, num_items: int) -> torch.Tensor:
    """Enumerate all ``(N + 1)^M`` valid deterministic combinatorial allocations.

    Each item m in {0, ..., M - 1} is assigned to 0 (kept by seller) or
    bidder i in {1, ..., N}. For every deterministic allocation a, bidder i
    receives the exact disjoint bundle S_i(a) = {m : a_m = i}.

    Returns:
        Float tensor ``A`` of shape ``(num_allocs, N, 2^M - 1)`` where
        ``A[a, i, mask - 1] = 1.0`` iff bidder ``i`` receives bundle ``mask``
        in allocation ``a``.
    """
    num_bundles = (1 << num_items) - 1
    num_allocs = (num_bidders + 1) ** num_items
    incidence = np.zeros((num_allocs, num_bidders, num_bundles), dtype=np.float32)

    for a_idx, assignment in enumerate(
        itertools.product(range(num_bidders + 1), repeat=num_items)
    ):
        masks = [0] * num_bidders
        for m, owner in enumerate(assignment):
            if owner > 0:
                masks[owner - 1] |= 1 << m
        for i, mask in enumerate(masks):
            if mask > 0:
                incidence[a_idx, i, mask - 1] = 1.0

    return torch.from_numpy(incidence)


class EquivariantCombinatorialRegretNet(nn.Module):
    """Differentiable combinatorial auction network with exact feasibility & IR."""

    def __init__(
        self,
        num_bidders: int = 4,
        num_items: int = 4,
        hidden_dim: int = 64,
        bid_scale: float = 10.0,
        use_role_embedding: bool = True,
    ) -> None:
        super().__init__()
        self.num_bidders = num_bidders
        self.num_items = num_items
        self.num_bundles = (1 << num_items) - 1
        self.bid_scale = float(bid_scale)
        self.use_role_embedding = use_role_embedding

        # Fixed exact allocation polytope incidence matrix: (A, N, K) -> flattened (A, N*K)
        inc = build_allocation_incidence(num_bidders, num_items)
        self.register_buffer("alloc_incidence_flat", inc.view(inc.shape[0], -1))
        self.num_allocs = inc.shape[0]

        role_dim = 8 if use_role_embedding else 0
        if use_role_embedding:
            self.role_emb = nn.Embedding(num_bidders, role_dim)
        else:
            self.role_emb = None

        # Layer 1: Per-bidder valuation encoder
        self.enc1 = nn.Sequential(
            nn.Linear(self.num_bundles + role_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Layer 2: Permutation-equivariant interaction layer ([h_i, mean(h), max(h)])
        self.enc2 = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Virtual-welfare residual head: predicts learned shading/boost delta_{i,k}
        # combined with scaled raw bids so the network starts near efficient WDP
        # and learns revenue-optimal combinatorial virtual valuations smoothly.
        self.virtual_delta_head = nn.Linear(hidden_dim, self.num_bundles)
        self.reserve_head = nn.Linear(hidden_dim * 2, 1)
        # Learnable inverse-temperature controlling allocation sharpness
        self.log_temp = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))

        # Payment fraction head -> sigmoid in (0, 1), guaranteeing IR >= 0
        self.pay_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Gentle initialization near welfare-maximizing allocation & moderate payments
        nn.init.normal_(self.virtual_delta_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.virtual_delta_head.bias)
        nn.init.zeros_(self.reserve_head.weight)
        nn.init.constant_(self.reserve_head.bias, 0.0)

    def forward(self, bids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute expected bundle allocation probabilities and payments.

        Args:
            bids: Tensor of shape ``(B, N, K)`` with non-negative bundle bids.

        Returns:
            ``(alloc_probs, payments)`` where:
              - ``alloc_probs`` has shape ``(B, N, K)`` (feasible expected bundle probs)
              - ``payments`` has shape ``(B, N)`` with ``0 <= p_i <= sum_k g_{i,k} b_{i,k}``
        """
        B, N, K = bids.shape
        bids_pos = torch.clamp(bids, min=0.0)
        bids_norm = bids_pos / self.bid_scale

        if self.role_emb is not None:
            role_ids = torch.arange(N, device=bids.device).unsqueeze(0).expand(B, N)
            r_feat = self.role_emb(role_ids)
            x_in = torch.cat([bids_norm, r_feat], dim=-1)
        else:
            x_in = bids_norm

        h1 = self.enc1(x_in)  # (B, N, H)
        h_mean = h1.mean(dim=1, keepdim=True).expand_as(h1)
        h_max = h1.max(dim=1, keepdim=True).values.expand_as(h1)
        h2 = h1 + self.enc2(torch.cat([h1, h_mean, h_max], dim=-1))  # (B, N, H)

        # Global market context for seller reserve & payment conditioning
        ctx_mean = h2.mean(dim=1)  # (B, H)
        ctx_max = h2.max(dim=1).values  # (B, H)
        ctx = torch.cat([ctx_mean, ctx_max], dim=-1)  # (B, 2H)

        # Virtual valuation scores per (bidder, bundle)
        delta = self.virtual_delta_head(h2)  # (B, N, K)
        # Positive softplus weight on raw bid plus learned virtual-value adjustment
        virtual_scores = bids_norm + 0.6 * delta  # (B, N, K)
        temp = torch.exp(torch.clamp(self.log_temp, -1.0, 3.0))

        # Project virtual scores onto all (N+1)^M deterministic allocations: (B, A)
        scores_flat = virtual_scores.reshape(B, N * K)
        alloc_logits = temp * torch.matmul(
            scores_flat, self.alloc_incidence_flat.t()
        )
        # Seller keeps-all (allocation 0) gets a learned reserve logit
        reserve_logit = self.reserve_head(ctx).squeeze(-1)  # (B,)
        alloc_logits = alloc_logits.clone()
        alloc_logits[:, 0] = alloc_logits[:, 0] + reserve_logit

        # Exact convex combination over deterministic combinatorial allocations
        alloc_weights = torch.softmax(alloc_logits, dim=-1)  # (B, A)
        g_flat = torch.matmul(alloc_weights, self.alloc_incidence_flat)  # (B, N*K)
        alloc_probs = g_flat.view(B, N, K)

        # Expected reported value won by each bidder: sum_k g_{i,k} * b_{i,k}
        exp_bid_won = (alloc_probs * bids_pos).sum(dim=-1)  # (B, N)
        win_prob = alloc_probs.sum(dim=-1)  # (B, N)

        pay_in = torch.cat(
            [
                h2,
                ctx_mean.unsqueeze(1).expand(B, N, -1),
                (exp_bid_won / self.bid_scale).unsqueeze(-1),
                win_prob.unsqueeze(-1),
            ],
            dim=-1,
        )
        pay_frac = torch.sigmoid(self.pay_head(pay_in).squeeze(-1))  # (B, N) in (0, 1)
        payments = pay_frac * exp_bid_won
        return alloc_probs, payments
