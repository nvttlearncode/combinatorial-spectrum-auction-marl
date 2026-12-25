"""Statistical inference helpers (CIs and paired significance tests)."""

from .stats import mean_ci95, bootstrap_ci95, paired_significance

__all__ = ["mean_ci95", "bootstrap_ci95", "paired_significance"]
