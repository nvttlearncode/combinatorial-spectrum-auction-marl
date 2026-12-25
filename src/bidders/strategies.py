"""Strategic bidding audits: Ex-Post Regret (IC gap) and Shill-Bidding attacks.

Provides:
  - ``scale_bidder_bids``: Uniform or targeted bid shading for strategic testing.
  - ``evaluate_mechanism_ex_post_regret``: Empirical ex-post incentive
    compatibility audit for any combinatorial auction mechanism (VCG, Core, CCA).
  - ``evaluate_shill_bidding``: False-name / shill-splitting attack simulator
    quantifying the classic VCG vulnerability vs. Core-Selecting resilience.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple
import numpy as np

from src.env.spectrum_market import AuctionInstance
from src.mechanisms.cca import run_cca
from src.mechanisms.core_selecting import solve_core_selecting
from src.mechanisms.vcg import solve_vcg


@dataclass
class RegretAuditResult:
    """Empirical ex-post regret audit for an auction instance."""

    mean_regret: float
    max_regret: float
    bidder_regrets: List[float]
    best_shading_factors: List[float]


@dataclass
class ShillAttackResult:
    """Outcome of a false-name shill-bidding attack against a mechanism."""

    mechanism: str
    target_bidder: int
    truthful_utility: float
    shill_utility: float
    shill_gain: float
    truthful_payment: float
    shill_total_payment: float
    attack_succeeded: bool


def scale_bidder_bids(
    instance: AuctionInstance,
    bidder_idx: int,
    alpha: float,
    target_mask: int | None = None,
) -> AuctionInstance:
    """Return a modified instance where bidder ``bidder_idx`` shades bids by ``alpha``."""
    new_bids = [dict(b) for b in instance.bids]
    if target_mask is None:
        new_bids[bidder_idx] = {
            m: max(0.0, float(v) * float(alpha))
            for m, v in instance.bids[bidder_idx].items()
            if float(v) * float(alpha) > 1e-12
        }
    else:
        bdict = dict(instance.bids[bidder_idx])
        if target_mask in bdict:
            scaled = max(0.0, float(bdict[target_mask]) * float(alpha))
            if scaled > 1e-12:
                bdict[target_mask] = scaled
            else:
                bdict.pop(target_mask, None)
        new_bids[bidder_idx] = bdict
    return instance.with_modified_bids(new_bids)


def _run_named_mechanism(
    instance: AuctionInstance,
    mechanism: str,
    true_instance: AuctionInstance | None = None,
) -> Tuple[List[int], List[float]]:
    """Unified wrapper returning (allocation_masks, payments) for exact mechanisms."""
    if mechanism == "vcg":
        res = solve_vcg(instance, check_core=False)
        return res.allocation, res.payments
    if mechanism == "core_selecting":
        res = solve_core_selecting(instance, mode="nearest_vcg")
        return res.allocation, res.payments
    if mechanism == "min_rev_core":
        res = solve_core_selecting(instance, mode="min_rev_nearest_vcg")
        return res.allocation, res.payments
    if mechanism == "cca":
        res = run_cca(instance, true_instance=true_instance)
        return res.allocation, res.payments
    raise ValueError(f"Unknown mechanism '{mechanism}'")


def evaluate_mechanism_ex_post_regret(
    instance: AuctionInstance,
    mechanism: str,
    shading_grid: Sequence[float] = (
        0.0,
        0.35,
        0.55,
        0.72,
        0.85,
        0.94,
        1.10,
    ),
    mechanism_callable: Callable[[AuctionInstance], Tuple[List[int], List[float]]]
    | None = None,
) -> RegretAuditResult:
    """Measure empirical ex-post regret across strategic shading & targeted bids.

    For each bidder i, fixes opponents at truthful bids v_{-i} and searches over:
      1. Uniform shading / overbidding multipliers alpha in ``shading_grid``
      2. Targeted shading on bidder i's winning bundle (specifically probes
         the Day-Milgrom manipulation direction in Core-Selecting auctions).
    """
    N = instance.num_bidders
    run_fn = (
        mechanism_callable
        if mechanism_callable is not None
        else lambda inst: _run_named_mechanism(inst, mechanism, true_instance=instance)
    )

    alloc_truth, pay_truth = run_fn(instance)
    u_truth = [
        instance.valuation(i, alloc_truth[i]) - float(pay_truth[i]) for i in range(N)
    ]

    regrets: List[float] = []
    best_alphas: List[float] = []

    for i in range(N):
        best_u = u_truth[i]
        best_alpha = 1.0

        # 1. Uniform shading / overbidding grid
        for alpha in shading_grid:
            mod_inst = scale_bidder_bids(instance, i, alpha)
            alloc_m, pay_m = run_fn(mod_inst)
            u_m = instance.valuation(i, alloc_m[i]) - float(pay_m[i])
            if u_m > best_u + 1e-9:
                best_u = u_m
                best_alpha = float(alpha)

        # 2. Targeted shading on truthful winning bundle (if winner)
        if alloc_truth[i] > 0:
            win_mask = alloc_truth[i]
            for alpha in (0.60, 0.78, 0.90):
                mod_inst = scale_bidder_bids(instance, i, alpha, target_mask=win_mask)
                alloc_m, pay_m = run_fn(mod_inst)
                u_m = instance.valuation(i, alloc_m[i]) - float(pay_m[i])
                if u_m > best_u + 1e-9:
                    best_u = u_m
                    best_alpha = float(alpha)

        regrets.append(float(max(0.0, best_u - u_truth[i])))
        best_alphas.append(best_alpha)

    return RegretAuditResult(
        mean_regret=float(np.mean(regrets)),
        max_regret=float(np.max(regrets)),
        bidder_regrets=regrets,
        best_shading_factors=best_alphas,
    )


def evaluate_shill_bidding(
    instance: AuctionInstance,
    mechanism: str,
    target_bidder: int | None = None,
) -> ShillAttackResult:
    """Simulate a 2-identity false-name (shill-splitting) attack.

    A bidder who values the full spectrum package (or a multi-license bundle)
    splits into two coordinated shill identities bidding aggressively on
    disjoint halves (S_A, S_B) of the market. Under VCG, splitting can collapse
    Clarke pivot payments to near zero; under Core-Selecting auctions, any
    blocking coalition forces combined shill payments to remain in the Core.
    """
    M = instance.num_items
    N = instance.num_bidders
    grand_mask = (1 << M) - 1

    # Default target: bidder with highest valuation for the grand bundle
    if target_bidder is None:
        target_bidder = int(
            np.argmax([instance.valuation(i, grand_mask) for i in range(N)])
        )

    alloc_t, pay_t = _run_named_mechanism(instance, mechanism, true_instance=instance)
    v_truth = instance.valuation(target_bidder, alloc_t[target_bidder])
    p_truth = float(pay_t[target_bidder])
    u_truth = v_truth - p_truth

    v_grand = instance.valuation(target_bidder, grand_mask)
    if v_grand <= 1e-9 or M < 2:
        return ShillAttackResult(
            mechanism=mechanism,
            target_bidder=target_bidder,
            truthful_utility=u_truth,
            shill_utility=u_truth,
            shill_gain=0.0,
            truthful_payment=p_truth,
            shill_total_payment=p_truth,
            attack_succeeded=False,
        )

    # Candidate disjoint bipartitions of the M licenses
    half = M // 2
    part_a1 = (1 << half) - 1
    part_b1 = grand_mask ^ part_a1
    partitions: List[Tuple[int, int]] = [(part_a1, part_b1)]
    if M == 4:
        # Also test vertical split on 2x2 grid: {0,2} vs {1,3}
        partitions.append((0b0101, 0b1010))

    best_shill_u = u_truth
    best_shill_pay = p_truth

    # Shill overbid fractions relative to attacker's true grand-bundle valuation
    bid_fracs = [0.65, 0.85, 1.05, 1.30]
    other_bids = [dict(instance.bids[j]) for j in range(N) if j != target_bidder]
    other_roles = [instance.bidder_roles[j] for j in range(N) if j != target_bidder]

    for mask_a, mask_b in partitions:
        for frac in bid_fracs:
            shill_bid_a = {mask_a: float(v_grand * frac)}
            shill_bid_b = {mask_b: float(v_grand * frac)}
            shill_inst = AuctionInstance(
                num_items=M,
                num_bidders=len(other_bids) + 2,
                bids=other_bids + [shill_bid_a, shill_bid_b],
                bidder_roles=other_roles + ["shill_A", "shill_B"],
                scenario=instance.scenario,
                adjacency=list(instance.adjacency),
            )
            alloc_s, pay_s = _run_named_mechanism(shill_inst, mechanism)
            idx_a = len(other_bids)
            idx_b = len(other_bids) + 1
            combined_mask = alloc_s[idx_a] | alloc_s[idx_b]
            total_pay_s = float(pay_s[idx_a] + pay_s[idx_b])
            u_s = instance.valuation(target_bidder, combined_mask) - total_pay_s
            if u_s > best_shill_u + 1e-8:
                best_shill_u = u_s
                best_shill_pay = total_pay_s

    gain = float(max(0.0, best_shill_u - u_truth))
    return ShillAttackResult(
        mechanism=mechanism,
        target_bidder=target_bidder,
        truthful_utility=float(u_truth),
        shill_utility=float(best_shill_u),
        shill_gain=gain,
        truthful_payment=float(p_truth),
        shill_total_payment=float(best_shill_pay),
        attack_succeeded=gain > 1e-5,
    )
