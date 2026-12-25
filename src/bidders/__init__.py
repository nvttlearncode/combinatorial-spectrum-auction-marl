"""Strategic bidding behaviors, shill-bidding attacks, and MARL bidders."""

from .strategies import (
    ShillAttackResult,
    RegretAuditResult,
    scale_bidder_bids,
    evaluate_mechanism_ex_post_regret,
    evaluate_shill_bidding,
)
from .marl import (
    Exp3ShadingBidder,
    PPOShadingBidder,
    MARLEpisodeRecord,
    MARLSimulationResult,
    run_marl_simulation,
)

__all__ = [
    "ShillAttackResult",
    "RegretAuditResult",
    "scale_bidder_bids",
    "evaluate_mechanism_ex_post_regret",
    "evaluate_shill_bidding",
    "Exp3ShadingBidder",
    "PPOShadingBidder",
    "MARLEpisodeRecord",
    "MARLSimulationResult",
    "run_marl_simulation",
]
