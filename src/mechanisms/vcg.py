r"""Vickrey-Clarke-Groves (VCG) Mechanism and Exact Blocking-Coalition Oracle.

Computes:
  - Exact socially efficient allocation via WDP
  - Exact Clarke pivot payments p_i^VCG = W(N \ {i}) - sum_{j != i} v_j(x_j*)
  - Exact blocking coalition core violation via Day-Raghavan separation MILP
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import time

from src.env.spectrum_market import AuctionInstance
from .wdp import WDPResult, solve_wdp_milp


@dataclass
class BlockingCoalitionResult:
    """Result of the exact blocking coalition separation oracle."""

    violation: float
    coalition: List[int]
    coalition_welfare: float
    coalition_allocation: List[int]
    solve_time_ms: float


@dataclass
class VCGResult:
    """Complete outcome of the VCG mechanism."""

    allocation: List[int]
    payments: List[float]
    utilities: List[float]
    bidder_values: List[float]
    welfare: float
    revenue: float
    core_violation: float
    blocking_coalition: List[int]
    solve_time_ms: float

    @property
    def winners(self) -> List[int]:
        return [i for i, mask in enumerate(self.allocation) if mask > 0]


def compute_core_violation(
    instance: AuctionInstance,
    allocation: List[int],
    payments: List[float],
) -> BlockingCoalitionResult:
    """Solve the exact Day-Raghavan (2007) Blocking Coalition Separation MILP.

    Given an outcome (allocation x, payments p) with winner utilities
    pi_i = v_i(x_i) - p_i (for winners) and 0 (for losers), a coalition C subset N
    with the seller blocks the outcome iff:
        W(C) > sum_{i in N} p_i + sum_{i in C} pi_i
    Finding the maximally blocking coalition reduces to a single exact WDP
    with adjusted bids (v_{i,b} - pi_i) (since pi_i >= 0 for IR outcomes).
    """
    t0 = time.perf_counter()
    N = instance.num_bidders
    total_revenue = float(sum(payments))

    # Payoff pi_i = max(0, v_i(x_i) - p_i) for every bidder
    # Note: if an outcome violates IR (pi_i < 0), that bidder would prefer leaving
    # to earn 0, so the exact separation uses offset max(0, pi_i) and checks IR separately.
    offsets: Dict[int, float] = {}
    for i in range(N):
        v_i = instance.valuation(i, allocation[i])
        pi_i = v_i - float(payments[i])
        offsets[i] = max(0.0, pi_i)

    sep_wdp: WDPResult = solve_wdp_milp(instance, bid_offsets=offsets)
    coalition = sep_wdp.winners

    # True coalition welfare W(C) achieved by the separating allocation
    coalition_welfare = sum(
        instance.valuation(i, sep_wdp.allocation[i]) for i in coalition
    )
    coalition_utilities = sum(offsets[i] for i in coalition)
    raw_gap = coalition_welfare - coalition_utilities - total_revenue
    violation = float(max(0.0, raw_gap))

    dt = (time.perf_counter() - t0) * 1000.0
    return BlockingCoalitionResult(
        violation=violation,
        coalition=coalition,
        coalition_welfare=float(coalition_welfare),
        coalition_allocation=sep_wdp.allocation,
        solve_time_ms=dt,
    )


def solve_vcg(instance: AuctionInstance, check_core: bool = True) -> VCGResult:
    """Solve exact VCG allocation, Clarke pivot payments, and core diagnostics."""
    t0 = time.perf_counter()
    N = instance.num_bidders

    wdp_all = solve_wdp_milp(instance)
    allocation = wdp_all.allocation
    bidder_values = wdp_all.bidder_values
    welfare = wdp_all.welfare

    payments = [0.0] * N
    utilities = [0.0] * N

    for i in range(N):
        if allocation[i] == 0:
            payments[i] = 0.0
            utilities[i] = 0.0
            continue
        others = [j for j in range(N) if j != i]
        wdp_without_i = solve_wdp_milp(instance, active_bidders=others)
        others_value_with_i = welfare - bidder_values[i]
        p_i = max(0.0, wdp_without_i.welfare - others_value_with_i)
        # Numerical safeguard: Clarke pivot always satisfies 0 <= p_i <= v_i(x_i*)
        p_i = min(p_i, bidder_values[i])
        payments[i] = float(p_i)
        utilities[i] = float(bidder_values[i] - p_i)

    revenue = float(sum(payments))

    if check_core:
        blocking = compute_core_violation(instance, allocation, payments)
        core_viol = blocking.violation
        blocking_coal = blocking.coalition if core_viol > 1e-8 else []
    else:
        core_viol = 0.0
        blocking_coal = []

    dt = (time.perf_counter() - t0) * 1000.0
    return VCGResult(
        allocation=allocation,
        payments=payments,
        utilities=utilities,
        bidder_values=bidder_values,
        welfare=float(welfare),
        revenue=revenue,
        core_violation=core_viol,
        blocking_coalition=blocking_coal,
        solve_time_ms=dt,
    )
