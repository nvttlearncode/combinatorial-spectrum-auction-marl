"""Combinatorial Clock Auction (CCA — Ausubel, Cramton & Milgrom 2006).

Implements a faithful three-stage spectrum CCA:
  Stage 1 — Clock Phase:
    Multi-round ascending item prices driven by excess demand, governed by a
    monotonic Eligibility-Point Activity Rule (each bidder's demanded package
    size cannot exceed their eligibility from the preceding clock round).
  Stage 2 — Supplementary Bids Round:
    Bidders submit supplementary XOR bids on additional packages, subject to
    the GARP / Revealed-Preference Activity Rule cap derived from the final
    clock round (and eligibility-reducing rounds).
  Stage 3 — Assignment & Core-Selecting Pricing:
    Combines all clock-round bids and valid supplementary bids into an XOR bid
    menu, solves the exact WDP, and computes Nearest-VCG Core-Selecting
    payments via our Cutting-Plane solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import time
import numpy as np

from src.env.spectrum_market import AuctionInstance
from .core_selecting import solve_core_selecting
from .vcg import compute_core_violation
from .wdp import solve_wdp_milp


@dataclass
class CCARoundRecord:
    """State recorded at each round of the CCA Clock Phase."""

    round_idx: int
    prices: List[float]
    demanded_masks: List[int]
    item_demand: List[int]
    excess_demand: List[int]
    eligibilities: List[int]


@dataclass
class CCAResult:
    """Complete outcome of the Combinatorial Clock Auction."""

    allocation: List[int]
    payments: List[float]
    utilities: List[float]
    true_bidder_values: List[float]
    true_welfare: float
    optimal_welfare: float
    allocative_efficiency: float
    revenue: float
    core_violation_submitted: float
    core_violation_true: float
    clock_rounds: int
    activity_rule_valid: bool
    solve_time_ms: float
    round_history: List[CCARoundRecord] = field(default_factory=list)
    final_clock_prices: List[float] = field(default_factory=list)


def _bundle_price(mask: int, prices: np.ndarray) -> float:
    """Compute linear clock price sum_{m in mask} price[m]."""
    total = 0.0
    tmp = mask
    while tmp:
        lsb = tmp & -tmp
        m = lsb.bit_length() - 1
        total += float(prices[m])
        tmp ^= lsb
    return total


def run_cca(
    instance: AuctionInstance,
    reserve_price: float = 0.25,
    price_increment_frac: float = 0.20,
    min_increment: float = 0.22,
    max_clock_rounds: int = 60,
    supplementary_top_k: int = 3,
    true_instance: AuctionInstance | None = None,
) -> CCAResult:
    """Run a full 3-stage Combinatorial Clock Auction (CCA).

    Args:
        instance: Bid profile submitted to the CCA (equal to true values for
            truthful bidders, or shaded/strategic bids when testing MARL).
        reserve_price: Opening clock price per spectrum license.
        price_increment_frac: Proportional clock price hike on over-demanded items.
        min_increment: Minimum absolute price increment per round.
        max_clock_rounds: Safety cap on number of clock rounds.
        supplementary_top_k: Maximum supplementary bundles per bidder.
        true_instance: Optional ground-truth valuation instance for measuring
            true allocative efficiency and utilities when ``instance`` is strategic.

    Returns:
        ``CCAResult`` with full clock trace, efficiency, revenue, and core metrics.
    """
    t0 = time.perf_counter()
    M = instance.num_items
    N = instance.num_bidders
    truth = true_instance if true_instance is not None else instance

    prices = np.full(M, float(reserve_price), dtype=np.float64)
    eligibilities = [M] * N  # Each license carries 1 eligibility point

    # Track all clock bids and eligibility-drop checkpoints for GARP cap
    submitted_bids: List[Dict[int, float]] = [{} for _ in range(N)]
    # Store (round_prices, demanded_mask, clock_bid_amount, eligibility_after)
    bidder_clock_history: List[List[Tuple[np.ndarray, int, float, int]]] = [
        [] for _ in range(N)
    ]
    round_history: List[CCARoundRecord] = []
    activity_rule_valid = True

    for r in range(max_clock_rounds):
        demanded_masks = [0] * N
        item_demand = [0] * M
        next_elig = list(eligibilities)

        for i in range(N):
            best_mask = 0
            best_surplus = 0.0  # Empty bundle always yields 0 surplus
            elig_i = eligibilities[i]

            for mask, val in instance.bids[i].items():
                if mask <= 0:
                    continue
                size = mask.bit_count()
                if size > elig_i:
                    continue
                cost = _bundle_price(mask, prices)
                surplus = float(val) - cost
                if surplus > best_surplus + 1e-12:
                    best_surplus = surplus
                    best_mask = mask

            demanded_masks[i] = best_mask
            new_size = best_mask.bit_count()
            if new_size > elig_i:
                activity_rule_valid = False
            next_elig[i] = new_size

            if best_mask > 0:
                clock_bid = _bundle_price(best_mask, prices)
                # Record clock bid (keep highest submitted bid per package)
                prev = submitted_bids[i].get(best_mask, 0.0)
                if clock_bid > prev:
                    submitted_bids[i][best_mask] = clock_bid
                bidder_clock_history[i].append(
                    (prices.copy(), best_mask, clock_bid, new_size)
                )
                tmp = best_mask
                while tmp:
                    lsb = tmp & -tmp
                    m = lsb.bit_length() - 1
                    item_demand[m] += 1
                    tmp ^= lsb
            else:
                bidder_clock_history[i].append((prices.copy(), 0, 0.0, 0))

        excess_demand = [max(0, d - 1) for d in item_demand]
        round_history.append(
            CCARoundRecord(
                round_idx=r,
                prices=[float(x) for x in prices],
                demanded_masks=list(demanded_masks),
                item_demand=list(item_demand),
                excess_demand=list(excess_demand),
                eligibilities=list(next_elig),
            )
        )
        eligibilities = next_elig

        if all(ex == 0 for ex in excess_demand):
            break

        # Increase prices only on licenses with excess demand > 0
        for m in range(M):
            if excess_demand[m] > 0:
                step = max(min_increment, price_increment_frac * prices[m])
                prices[m] += step

    # Stage 2: Supplementary Bids Round with Revealed-Preference (GARP) Cap
    final_prices = prices.copy()
    for i in range(N):
        hist_i = bidder_clock_history[i]
        # Identify constraining rounds: final clock round + any round where eligibility dropped
        constraining_rounds: List[Tuple[np.ndarray, int, float]] = []
        if hist_i:
            prev_e = M
            for p_vec, d_mask, d_bid, e_after in hist_i:
                if e_after < prev_e:
                    constraining_rounds.append((p_vec, d_mask, d_bid))
                prev_e = e_after
            p_last, m_last, b_last, _ = hist_i[-1]
            constraining_rounds.append((p_last, m_last, b_last))

        # Rank candidate supplementary bundles by surplus at final clock prices
        candidates: List[Tuple[float, int, float]] = []
        for mask, val in instance.bids[i].items():
            if mask <= 0 or val <= 1e-12:
                continue
            surplus_final = float(val) - _bundle_price(mask, final_prices)
            candidates.append((surplus_final, mask, float(val)))
        candidates.sort(key=lambda t: t[0], reverse=True)

        # Final clock package is uncapped up to true valuation; other packages
        # respect revealed-preference caps from eligibility-constraining rounds.
        final_demanded = hist_i[-1][1] if hist_i else 0
        for _, mask, val in candidates[:supplementary_top_k]:
            cap = val
            if mask != final_demanded and constraining_rounds:
                for p_vec, d_mask, _ in constraining_rounds:
                    if mask.bit_count() > d_mask.bit_count():
                        # GARP revealed-preference cap relative to bidder's own
                        # highest bid on d_mask at constraining prices p_vec:
                        #   b(mask) - p_vec(mask) <= b(d_mask) - p_vec(d_mask)
                        b_ref = submitted_bids[i].get(d_mask, _bundle_price(d_mask, p_vec))
                        rp_cap = b_ref + _bundle_price(mask, p_vec) - _bundle_price(d_mask, p_vec)
                        if rp_cap < cap:
                            cap = rp_cap
            # Bid must at least cover opening reserve price for its items
            min_reserve = reserve_price * mask.bit_count()
            supp_bid = min(val, cap)
            if supp_bid >= min_reserve - 1e-9:
                prev = submitted_bids[i].get(mask, 0.0)
                if supp_bid > prev:
                    submitted_bids[i][mask] = float(max(0.0, supp_bid))

    # Stage 3: Assignment (WDP) + Core-Selecting Base Pricing on submitted XOR bids
    cca_bid_instance = instance.with_modified_bids(submitted_bids)
    core_res = solve_core_selecting(cca_bid_instance, mode="nearest_vcg")

    allocation = core_res.allocation
    payments = core_res.payments
    true_vals = [truth.valuation(i, allocation[i]) for i in range(N)]
    true_welfare = float(sum(true_vals))
    utilities = [
        float(true_vals[i] - payments[i]) if allocation[i] > 0 else 0.0
        for i in range(N)
    ]

    # Reference exact optimal welfare on ground-truth valuations
    opt_wdp = solve_wdp_milp(truth)
    eff = (true_welfare / opt_wdp.welfare) if opt_wdp.welfare > 1e-12 else 1.0

    # Core violation evaluated on true valuations (in addition to submitted bids)
    true_blocking = compute_core_violation(truth, allocation, payments)

    dt = (time.perf_counter() - t0) * 1000.0
    return CCAResult(
        allocation=allocation,
        payments=payments,
        utilities=utilities,
        true_bidder_values=true_vals,
        true_welfare=true_welfare,
        optimal_welfare=float(opt_wdp.welfare),
        allocative_efficiency=float(eff),
        revenue=float(sum(payments)),
        core_violation_submitted=float(core_res.core_violation),
        core_violation_true=float(true_blocking.violation),
        clock_rounds=len(round_history),
        activity_rule_valid=activity_rule_valid,
        solve_time_ms=dt,
        round_history=round_history,
        final_clock_prices=[float(x) for x in final_prices],
    )
