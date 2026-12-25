"""Differentiable Mechanism Design: Combinatorial RegretNet in PyTorch."""

from .regretnet import (
    EquivariantCombinatorialRegretNet,
    build_allocation_incidence,
)
from .trainer import (
    RegretNetConfig,
    EpochMetrics,
    RegretNetEvalSummary,
    train_regretnet,
    evaluate_regretnet,
    compute_adversarial_regret,
)

__all__ = [
    "EquivariantCombinatorialRegretNet",
    "build_allocation_incidence",
    "RegretNetConfig",
    "EpochMetrics",
    "RegretNetEvalSummary",
    "train_regretnet",
    "evaluate_regretnet",
    "compute_adversarial_regret",
]
