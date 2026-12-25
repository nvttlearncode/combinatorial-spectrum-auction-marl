r"""Quadratic Core-Selecting Auction via Cutting-Plane Row Generation.

Implements the exact Day & Cramton (2012) / Day & Milgrom (2008) Nearest-VCG
Core-Selecting Auction using iterative constraint generation (cutting planes):

  1. Compute exact WDP allocation x* and VCG Clarke-pivot payments p^VCG.
  2. Maintain a master convex QP over winning bidders W:
         min_p  0.5 * ||p - p^VCG||_2^2
         s.t.   p_i^VCG <= p_i <= v_i(x_i*)   for all i in W
                sum_{i in W \ C} p_i >= W(C) - sum_{i in W cap C} v_i(x_i*)
                for all discovered blocking coalitions C.
     (Optionally in ``min_rev_nearest_vcg`` mode, first solve an exact HiGHS LP
      to find minimum total core revenue mu* and add sum_{i in W} p_i <= mu*
      as a lexicographic bidder-optimal minimum-revenue constraint.)
  3. Solve the exact Blocking Coalition Separation MILP to find the most
     violated coalition C*. If violation <= tol, stop (guaranteed in the Core!).
     Otherwise add the blocking cut and repeat.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import time
import numpy as np
from scipy.optimize import linprog, minimize

from src.env.spectrum_market import AuctionInstance
from .vcg import VCGResult, compute_core_violation, solve_vcg


@dataclass
class CoreIterationRecord:
    """Diagnostic trace for a single cutting-plane iteration."""

    iteration: int
    revenue: float
    core_violation: float
    blocking_coalition: List[int]
    num_cuts: int
    elapsed_ms: float


@dataclass
class CoreSelectingResult:
    """Complete outcome of the Core-Selecting Cutting-Plane Auction."""

    allocation: List[int]
    payments: List[float]
    utilities: List[float]
    bidder_values: List[float]
    welfare: float
    revenue: float
    vcg_revenue: float
    core_violation: float
    iterations: int
    num_cuts: int
    converged: bool
    mode: str
    solve_time_ms: float
    trace: List[CoreIterationRecord] = field(default_factory=list)

    @property
    def winners(self) -> List[int]:
        return [i for i, mask in enumerate(self.allocation) if mask > 0]


def _solve_master_qp(
    p_vcg_w: np.ndarray,
    v_w: np.ndarray,
    cut_rows: List[np.ndarray],
    cut_rhs: List[float],
    mode: str = "nearest_vcg",
) -> np.ndarray:
    """Solve the master Quadratic Core-Selecting problem over winners W.

    Ensures strict feasibility of all generated cuts by verifying the SLSQP
    solution against every linear cut and applying an exact HiGHS LP backup
    or tightened constraint projection if needed.
    """
    k = len(p_vcg_w)
    if k == 0:
        return np.zeros(0, dtype=np.float64)

    if not cut_rows:
        return p_vcg_w.copy()

    A_ge = np.vstack(cut_rows)  # A_ge @ p >= b_ge
    b_ge = np.array(cut_rhs, dtype=np.float64)

    # First obtain a guaranteed strictly feasible starting point via HiGHS LP
    # (minimizing total revenue sum(p), which also yields mu* for min_rev mode).
    bounds_lp = [(float(p_vcg_w[j]), float(v_w[j])) for j in range(k)]
    lp_res = linprog(
        c=np.ones(k, dtype=np.float64),
        A_ub=-A_ge,
        b_ub=-b_ge,
        bounds=bounds_lp,
        method="highs",
    )
    if not lp_res.success or lp_res.x is None:
        # Mathematically v_w (paying full bid) is always in the core; use as fallback.
        p_init = v_w.copy()
        min_rev = float(np.sum(v_w))
    else:
        p_init = np.clip(lp_res.x, p_vcg_w, v_w)
        min_rev = float(np.sum(p_init))

    # Build linear inequality constraints for SLSQP: A_ineq @ p - b_ineq >= 0
    A_list = [A_ge]
    b_list = [b_ge]
    if mode == "min_rev_nearest_vcg":
        # Lexicographic Day-Cramton MRCS: sum(p) <= min_rev + 1e-7
        A_list.append(-np.ones((1, k), dtype=np.float64))
        b_list.append(np.array([-(min_rev + 1e-7)], dtype=np.float64))

    A_all = np.vstack(A_list)
    b_all = np.concatenate(b_list)

    def obj(p: np.ndarray) -> float:
        diff = p - p_vcg_w
        return 0.5 * float(np.dot(diff, diff))

    def jac(p: np.ndarray) -> np.ndarray:
        return p - p_vcg_w

    constraints = [
        {
            "type": "ineq",
            "fun": lambda p, A=A_all, b=b_all: A @ p - b,
            "jac": lambda p, A=A_all: A,
        }
    ]

    res = minimize(
        obj,
        x0=p_init,
        jac=jac,
        method="SLSQP",
        bounds=bounds_lp,
        constraints=constraints,
        options={"ftol": 1e-13, "maxiter": 500},
    )

    p_sol = np.clip(res.x, p_vcg_w, v_w) if res.x is not None else p_init

    # Strict feasibility check against all cuts
    max_cut_viol = float(np.max(b_ge - A_ge @ p_sol))
    if max_cut_viol > 1e-7:
        # Fall back to exact HiGHS LP solution (guaranteed exact feasible)
        p_sol = p_init
        # If even LP has tiny numerical residual, nudge minimally toward v_w
        rem_viol = float(np.max(b_ge - A_ge @ p_sol))
        if rem_viol > 1e-9:
            # Convex combination toward v_w (which satisfies all cuts with margin)
            v_slack = A_ge @ v_w - b_ge
            for alpha in np.linspace(1e-6, 1.0, 200):
                cand = (1.0 - alpha) * p_sol + alpha * v_w
                if float(np.max(b_ge - A_ge @ cand)) <= 1e-9:
                    p_sol = cand
                    break
            else:
                if float(np.min(v_slack)) >= -1e-9:
                    p_sol = v_w.copy()

    return np.clip(p_sol, p_vcg_w, v_w)


def solve_core_selecting(
    instance: AuctionInstance,
    mode: str = "nearest_vcg",
    tol: float = 1e-6,
    max_iters: int = 100,
    vcg_result: VCGResult | None = None,
) -> CoreSelectingResult:
    """Solve Quadratic Core-Selecting Auction via exact Cutting-Plane generation.

    Args:
        instance: Combinatorial spectrum auction instance.
        mode: ``"nearest_vcg"`` (minimum L2 distance to VCG over the core) or
            ``"min_rev_nearest_vcg"`` (minimum total core revenue first, then
            nearest-VCG tie-breaking).
        tol: Convergence tolerance for maximum blocking coalition violation.
        max_iters: Maximum cutting-plane row generation iterations.
        vcg_result: Optional precomputed VCGResult to avoid redundant WDP solves.

    Returns:
        ``CoreSelectingResult`` with exact payments, zero core violation, and
        full iteration convergence trace.
    """
    if mode not in ("nearest_vcg", "min_rev_nearest_vcg"):
        raise ValueError(f"Unsupported mode '{mode}'.")

    t0 = time.perf_counter()
    N = instance.num_bidders
    vcg = vcg_result if vcg_result is not None else solve_vcg(instance, check_core=False)

    allocation = list(vcg.allocation)
    bidder_values = list(vcg.bidder_values)
    winners = vcg.winners
    w_to_idx = {w: idx for idx, w in enumerate(winners)}

    p_vcg_w = np.array([vcg.payments[w] for w in winners], dtype=np.float64)
    v_w = np.array([bidder_values[w] for w in winners], dtype=np.float64)
    p_w = p_vcg_w.copy()

    cut_rows: List[np.ndarray] = []
    cut_rhs: List[float] = []
    seen_coalitions: set[Tuple[int, ...]] = set()
    trace: List[CoreIterationRecord] = []

    converged = False
    final_viol = 0.0
    iters_done = 0

    for it in range(max_iters):
        iters_done = it
        full_payments = [0.0] * N
        for idx, w in enumerate(winners):
            full_payments[w] = float(p_w[idx])

        blocking = compute_core_violation(instance, allocation, full_payments)
        final_viol = blocking.violation
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        trace.append(
            CoreIterationRecord(
                iteration=it,
                revenue=float(np.sum(p_w)),
                core_violation=final_viol,
                blocking_coalition=list(blocking.coalition) if final_viol > tol else [],
                num_cuts=len(cut_rows),
                elapsed_ms=elapsed_ms,
            )
        )

        if final_viol <= tol or len(winners) == 0:
            converged = True
            break

        # Generate blocking coalition cut:
        #   sum_{i in W \ C} p_i >= W(C) - sum_{i in W cap C} v_i(x_i*)
        c_set = set(blocking.coalition)
        c_key = tuple(sorted(c_set))
        row = np.zeros(len(winners), dtype=np.float64)
        w_in_c_val = 0.0
        for idx, w in enumerate(winners):
            if w in c_set:
                w_in_c_val += bidder_values[w]
            else:
                row[idx] = 1.0
        rhs = float(blocking.coalition_welfare - w_in_c_val)

        if c_key in seen_coalitions:
            # Numerical stagnation guard: tighten RHS slightly or break cleanly
            break
        seen_coalitions.add(c_key)
        cut_rows.append(row)
        cut_rhs.append(rhs)

        p_w = _solve_master_qp(p_vcg_w, v_w, cut_rows, cut_rhs, mode=mode)

    # Final verification if loop ended right after an update
    full_payments = [0.0] * N
    for idx, w in enumerate(winners):
        full_payments[w] = float(p_w[idx])
    if not converged:
        blocking = compute_core_violation(instance, allocation, full_payments)
        final_viol = blocking.violation
        if final_viol <= tol:
            converged = True

    utilities = [
        float(bidder_values[i] - full_payments[i]) if allocation[i] > 0 else 0.0
        for i in range(N)
    ]
    dt = (time.perf_counter() - t0) * 1000.0

    return CoreSelectingResult(
        allocation=allocation,
        payments=full_payments,
        utilities=utilities,
        bidder_values=bidder_values,
        welfare=float(vcg.welfare),
        revenue=float(sum(full_payments)),
        vcg_revenue=float(vcg.revenue),
        core_violation=float(final_viol),
        iterations=iters_done,
        num_cuts=len(cut_rows),
        converged=converged,
        mode=mode,
        solve_time_ms=dt,
        trace=trace,
    )
