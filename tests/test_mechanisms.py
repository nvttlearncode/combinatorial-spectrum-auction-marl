"""Pytest verification of exact Mechanism Design theorems and invariants.

Tests:
  - Exact WDP optimality (HiGHS MILP vs. Exact Branch-and-Bound)
  - VCG Clarke-pivot payments, IR >= 0, DSIC (ex-post regret = 0), and
    analytic Local-Global core violation & shill-bidding vulnerability
  - Core-Selecting Cutting-Plane convergence: core_violation <= 1e-6,
    IR >= 0, p >= p^VCG, and shill-bidding resistance
  - CCA Eligibility-Point Activity Rule and Core stability
"""

from __future__ import annotations

import pytest

from src.env.spectrum_market import AuctionInstance, SpectrumMarketGenerator, bundle_to_mask
from src.mechanisms.wdp import solve_wdp_bnb, solve_wdp_milp
from src.mechanisms.vcg import solve_vcg
from src.mechanisms.core_selecting import solve_core_selecting
from src.mechanisms.cca import run_cca
from src.bidders.strategies import (
    evaluate_mechanism_ex_post_regret,
    evaluate_shill_bidding,
)


def _make_textbook_local_global() -> AuctionInstance:
    """Classic Ausubel-Milgrom / Day-Cramton Local-Global spectrum example.

    4 licenses: {0,1} (North), {2,3} (South).
      - Local 0 values {0,1} at 8.0
      - Local 1 values {2,3} at 8.0
      - Global 2 values {0,1,2,3} at 10.0
    Exact theory:
      - WDP: Local 0 + Local 1 win, welfare = 16.0
      - VCG: p_0 = 10 - 8 = 2.0, p_1 = 10 - 8 = 2.0 -> revenue = 4.0
      - Blocking coalition {Global 2}: W({G}) = 10 > 4 -> core_violation = 6.0
      - Nearest-VCG Core-Selecting: p_0 = 5.0, p_1 = 5.0 -> revenue = 10.0, core_violation = 0.0
    """
    m_north = bundle_to_mask([0, 1])
    m_south = bundle_to_mask([2, 3])
    m_all = bundle_to_mask([0, 1, 2, 3])
    return AuctionInstance(
        num_items=4,
        num_bidders=3,
        bids=[
            {m_north: 8.0},
            {m_south: 8.0},
            {m_all: 10.0},
        ],
        bidder_roles=["local_0", "local_1", "global_national"],
        scenario="textbook_local_global",
    )


def _check_allocation_valid(allocation: list[int], num_items: int) -> None:
    """Assert pairwise disjoint bundles inside [0, 2^M - 1]."""
    seen = 0
    full_mask = (1 << num_items) - 1
    for mask in allocation:
        assert 0 <= mask <= full_mask
        assert (seen & mask) == 0, "Overlapping item allocation detected!"
        seen |= mask


@pytest.mark.parametrize("scenario", SpectrumMarketGenerator.SUPPORTED_SCENARIOS)
def test_wdp_milp_matches_exact_bnb(scenario: str) -> None:
    """Verify HiGHS MILP matches independent Exact Branch-and-Bound 100%."""
    gen = SpectrumMarketGenerator(scenario=scenario, num_items=4, num_bidders=4, seed=17)
    for inst in gen.sample_batch(10):
        res_milp = solve_wdp_milp(inst)
        res_bnb = solve_wdp_bnb(inst)
        _check_allocation_valid(res_milp.allocation, inst.num_items)
        _check_allocation_valid(res_bnb.allocation, inst.num_items)
        assert abs(res_milp.welfare - res_bnb.welfare) <= 1e-6


def test_textbook_local_global_vcg_and_core_exact() -> None:
    """Verify exact analytic VCG failure and Nearest-VCG Core restoration."""
    inst = _make_textbook_local_global()

    vcg = solve_vcg(inst, check_core=True)
    assert abs(vcg.welfare - 16.0) <= 1e-7
    assert abs(vcg.payments[0] - 2.0) <= 1e-7
    assert abs(vcg.payments[1] - 2.0) <= 1e-7
    assert abs(vcg.payments[2] - 0.0) <= 1e-7
    assert abs(vcg.revenue - 4.0) <= 1e-7
    assert abs(vcg.core_violation - 6.0) <= 1e-7
    assert vcg.blocking_coalition == [2]

    core = solve_core_selecting(inst, mode="nearest_vcg")
    assert core.converged
    assert core.core_violation <= 1e-6
    assert abs(core.payments[0] - 5.0) <= 1e-5
    assert abs(core.payments[1] - 5.0) <= 1e-5
    assert abs(core.revenue - 10.0) <= 1e-5
    assert all(u >= -1e-7 for u in core.utilities)


def test_vcg_dsic_truthfulness_and_ir() -> None:
    """Verify VCG has zero ex-post regret (DSIC) and IR >= 0 across scenarios."""
    for scenario in SpectrumMarketGenerator.SUPPORTED_SCENARIOS:
        gen = SpectrumMarketGenerator(scenario=scenario, num_items=4, num_bidders=4, seed=99)
        for inst in gen.sample_batch(6):
            vcg = solve_vcg(inst)
            assert all(u >= -1e-7 for u in vcg.utilities)
            assert all(p >= -1e-7 for p in vcg.payments)
            audit = evaluate_mechanism_ex_post_regret(inst, mechanism="vcg")
            assert audit.max_regret <= 1e-6, f"VCG regret violation: {audit.max_regret}"


@pytest.mark.parametrize("mode", ["nearest_vcg", "min_rev_nearest_vcg"])
@pytest.mark.parametrize("scenario", SpectrumMarketGenerator.SUPPORTED_SCENARIOS)
def test_core_selecting_invariants(mode: str, scenario: str) -> None:
    """Verify Core-Selecting achieves core_violation <= 1e-6, IR >= 0, p >= p^VCG."""
    gen = SpectrumMarketGenerator(scenario=scenario, num_items=4, num_bidders=4, seed=123)
    for inst in gen.sample_batch(10):
        vcg = solve_vcg(inst, check_core=True)
        core = solve_core_selecting(inst, mode=mode, vcg_result=vcg)
        assert core.converged
        assert core.core_violation <= 1e-6
        assert all(u >= -1e-6 for u in core.utilities)
        assert core.revenue >= vcg.revenue - 1e-6
        for p_c, p_v in zip(core.payments, vcg.payments):
            assert p_c >= p_v - 1e-6
        # Verify cutting-plane trace ends below tolerance
        assert core.trace[-1].core_violation <= 1e-6


def test_shill_bidding_vcg_vulnerability_vs_core_resilience() -> None:
    """Analytic shill-splitting collapses VCG revenue while Core blocks it completely."""
    m_all = bundle_to_mask([0, 1, 2, 3])
    inst = AuctionInstance(
        num_items=4,
        num_bidders=2,
        bids=[
            {m_all: 12.0},
            {m_all: 10.0},
        ],
        bidder_roles=["global_0", "global_1"],
        scenario="textbook_shill",
    )
    shill_vcg = evaluate_shill_bidding(inst, mechanism="vcg", target_bidder=0)
    shill_core = evaluate_shill_bidding(inst, mechanism="core_selecting", target_bidder=0)

    # Under VCG, Bidder 0 splits into two shills bidding high on {0,1} and {2,3}
    # and drops its payment from 10.0 all the way to 0.0 (gain = +10.0)!
    assert shill_vcg.attack_succeeded
    assert shill_vcg.shill_gain >= 9.9
    # Under Core-Selecting, blocking coalition {Bidder 1} enforces p_A + p_B >= 10.0 -> gain = 0!
    assert shill_core.shill_gain <= 1e-5
    assert not shill_core.attack_succeeded


@pytest.mark.parametrize("scenario", SpectrumMarketGenerator.SUPPORTED_SCENARIOS)
def test_cca_activity_rule_and_core_stability(scenario: str) -> None:
    """Verify CCA satisfies monotonic eligibility activity rule, IR >= 0, and Core."""
    gen = SpectrumMarketGenerator(scenario=scenario, num_items=4, num_bidders=4, seed=55)
    for inst in gen.sample_batch(6):
        res = run_cca(inst)
        _check_allocation_valid(res.allocation, inst.num_items)
        assert res.activity_rule_valid
        assert res.clock_rounds >= 1
        assert res.core_violation_submitted <= 1e-6
        assert all(u >= -1e-6 for u in res.utilities)
        assert 0.0 <= res.allocative_efficiency <= 1.0 + 1e-6
        # Check eligibility monotonicity across consecutive rounds
        for r_idx in range(1, len(res.round_history)):
            prev_e = res.round_history[r_idx - 1].eligibilities
            curr_e = res.round_history[r_idx].eligibilities
            for pe, ce in zip(prev_e, curr_e):
                assert ce <= pe
