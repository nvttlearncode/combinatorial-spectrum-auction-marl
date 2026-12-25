"""Exact Winner Determination Problem (WDP) solvers.

Provides two independent exact solvers for combinatorial XOR auctions:
  1. ``solve_wdp_milp``: HiGHS Branch-and-Cut MILP via ``scipy.optimize.milp``.
  2. ``solve_wdp_bnb``: Custom exact Branch-and-Bound with optimistic upper-bound
     pruning and bitmask item-conflict checking (for cross-verification and
     algorithmic runtime benchmarking).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from src.env.spectrum_market import AuctionInstance


@dataclass
class WDPResult:
    """Result of solving the exact Winner Determination Problem."""

    allocation: List[int]  # allocation[i] = winning bundle bitmask (0 if loser)
    welfare: float
    bidder_values: List[float]
    solve_time_ms: float
    solver: str
    status: str = "optimal"

    @property
    def winners(self) -> List[int]:
        return [i for i, mask in enumerate(self.allocation) if mask > 0]


def solve_wdp_milp(
    instance: AuctionInstance,
    active_bidders: Optional[Iterable[int]] = None,
    bid_offsets: Optional[Dict[int, float]] = None,
) -> WDPResult:
    """Solve the exact XOR Winner Determination Problem using SciPy HiGHS MILP.

    Args:
        instance: Auction instance with XOR bids.
        active_bidders: Optional subset of bidder indices allowed to participate.
        bid_offsets: Optional per-bidder scalar subtracted from every positive
            bundle bid of bidder ``i`` (used directly by the Day-Raghavan
            blocking coalition separation oracle).

    Returns:
        Exact optimal ``WDPResult``.
    """
    t0 = time.perf_counter()
    N = instance.num_bidders
    M = instance.num_items
    allowed: Set[int] = set(range(N)) if active_bidders is None else set(active_bidders)
    offsets = bid_offsets or {}

    # Collect decision variables (bidder_idx, bundle_mask, adjusted_value)
    var_info: List[Tuple[int, int, float]] = []
    for i in sorted(allowed):
        offset_i = float(offsets.get(i, 0.0))
        for mask, val in instance.bids[i].items():
            if mask <= 0:
                continue
            adj_val = float(val) - offset_i
            if adj_val > 1e-12:
                var_info.append((i, int(mask), adj_val))

    if not var_info:
        dt = (time.perf_counter() - t0) * 1000.0
        return WDPResult(
            allocation=[0] * N,
            welfare=0.0,
            bidder_values=[0.0] * N,
            solve_time_ms=dt,
            solver="highs_milp",
            status="optimal",
        )

    num_vars = len(var_info)
    c = np.array([-v for (_, _, v) in var_info], dtype=np.float64)

    # Map active bidders to compact constraint rows
    active_list = sorted({i for (i, _, _) in var_info})
    bidder_row = {b: idx for idx, b in enumerate(active_list)}
    n_b_rows = len(active_list)
    n_rows = n_b_rows + M

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []

    for col, (i, mask, _) in enumerate(var_info):
        # XOR constraint: sum_b x_{i,b} <= 1
        rows.append(bidder_row[i])
        cols.append(col)
        data.append(1.0)
        # Item supply constraints: sum_{i, b: m in b} x_{i,b} <= 1
        tmp = mask
        while tmp:
            lsb = tmp & -tmp
            m = lsb.bit_length() - 1
            rows.append(n_b_rows + m)
            cols.append(col)
            data.append(1.0)
            tmp ^= lsb

    A = csc_matrix((data, (rows, cols)), shape=(n_rows, num_vars), dtype=np.float64)
    constraints = LinearConstraint(A, -np.inf, np.ones(n_rows, dtype=np.float64))
    integrality = np.ones(num_vars, dtype=np.int8)
    bounds = Bounds(np.zeros(num_vars), np.ones(num_vars))

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"mip_rel_gap": 0.0, "presolve": True},
    )

    dt = (time.perf_counter() - t0) * 1000.0
    if not res.success or res.x is None:
        raise RuntimeError(f"HiGHS MILP failed with status {res.status}: {res.message}")

    allocation = [0] * N
    bidder_values = [0.0] * N
    total_welfare = 0.0
    for col, val_x in enumerate(res.x):
        if val_x > 0.5:
            i, mask, adj_val = var_info[col]
            allocation[i] = mask
            bidder_values[i] = adj_val
            total_welfare += adj_val

    return WDPResult(
        allocation=allocation,
        welfare=float(total_welfare),
        bidder_values=bidder_values,
        solve_time_ms=dt,
        solver="highs_milp",
        status="optimal",
    )


def solve_wdp_bnb(
    instance: AuctionInstance,
    active_bidders: Optional[Iterable[int]] = None,
    bid_offsets: Optional[Dict[int, float]] = None,
) -> WDPResult:
    """Exact Branch-and-Bound solver for XOR WDP with optimistic suffix pruning.

    Guarantees 100% globally optimal allocation and serves as an independent
    exact oracle to cross-verify HiGHS MILP and benchmark combinatorial scaling.
    """
    t0 = time.perf_counter()
    N = instance.num_bidders
    allowed = sorted(set(range(N)) if active_bidders is None else set(active_bidders))
    offsets = bid_offsets or {}

    # Prepare per-bidder sorted candidate lists (descending by adjusted value)
    bidder_candidates: List[Tuple[int, List[Tuple[int, float]]]] = []
    for i in allowed:
        offset_i = float(offsets.get(i, 0.0))
        cands = []
        for mask, val in instance.bids[i].items():
            if mask <= 0:
                continue
            adj_val = float(val) - offset_i
            if adj_val > 1e-12:
                cands.append((int(mask), adj_val))
        if cands:
            cands.sort(key=lambda pair: pair[1], reverse=True)
            bidder_candidates.append((i, cands))

    # Order bidders by their maximum bid descending for sharper early incumbent
    bidder_candidates.sort(key=lambda item: item[1][0][1], reverse=True)
    K = len(bidder_candidates)

    if K == 0:
        dt = (time.perf_counter() - t0) * 1000.0
        return WDPResult(
            allocation=[0] * N,
            welfare=0.0,
            bidder_values=[0.0] * N,
            solve_time_ms=dt,
            solver="exact_bnb",
            status="optimal",
        )

    # Optimistic suffix upper bound: sum of max bid of remaining bidders
    suffix_ub = [0.0] * (K + 1)
    for idx in range(K - 1, -1, -1):
        suffix_ub[idx] = suffix_ub[idx + 1] + bidder_candidates[idx][1][0][1]

    best_welfare = -1.0
    best_assign = [0] * K
    best_vals = [0.0] * K
    cur_assign = [0] * K
    cur_vals = [0.0] * K

    def dfs(idx: int, used_mask: int, cur_val: float) -> None:
        nonlocal best_welfare
        if idx == K:
            if cur_val > best_welfare:
                best_welfare = cur_val
                for j in range(K):
                    best_assign[j] = cur_assign[j]
                    best_vals[j] = cur_vals[j]
            return

        # Prune if even taking every remaining bidder's top bid cannot beat best
        if cur_val + suffix_ub[idx] <= best_welfare + 1e-12:
            return

        _, cands = bidder_candidates[idx]
        # Branch 1: try each feasible non-overlapping bundle in descending order
        for mask, val in cands:
            if (mask & used_mask) == 0:
                # Tighter local bound check
                if cur_val + val + suffix_ub[idx + 1] <= best_welfare + 1e-12:
                    break
                cur_assign[idx] = mask
                cur_vals[idx] = val
                dfs(idx + 1, used_mask | mask, cur_val + val)

        # Branch 2: bidder wins nothing
        cur_assign[idx] = 0
        cur_vals[idx] = 0.0
        if cur_val + suffix_ub[idx + 1] > best_welfare + 1e-12:
            dfs(idx + 1, used_mask, cur_val)

    dfs(0, 0, 0.0)

    allocation = [0] * N
    bidder_values = [0.0] * N
    for idx, (orig_bidder, _) in enumerate(bidder_candidates):
        allocation[orig_bidder] = best_assign[idx]
        bidder_values[orig_bidder] = best_vals[idx]

    dt = (time.perf_counter() - t0) * 1000.0
    return WDPResult(
        allocation=allocation,
        welfare=float(max(0.0, best_welfare)),
        bidder_values=bidder_values,
        solve_time_ms=dt,
        solver="exact_bnb",
        status="optimal",
    )
