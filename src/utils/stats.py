"""Statistical helpers: 95% Student-t / Bootstrap CIs and paired hypothesis tests."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple
import numpy as np
from scipy import stats


def mean_ci95(values: Sequence[float]) -> Tuple[float, float, float]:
    """Compute sample mean, std, and 95% Student-t CI half-width."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = float(np.mean(arr))
    if n == 1:
        return m, 0.0, 0.0
    sd = float(np.std(arr, ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return m, sd, float(t_crit * se)


def bootstrap_ci95(
    values: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute mean and percentile 95% bootstrap confidence interval (low, high)."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


def paired_significance(
    a: Sequence[float],
    b: Sequence[float],
) -> Dict[str, float]:
    """Compute paired t-test and Wilcoxon signed-rank test between matched samples."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    diff = x - y
    mean_diff, _, ci95 = mean_ci95(diff)

    if np.all(np.abs(diff) <= 1e-12):
        return {
            "mean_diff": 0.0,
            "diff_ci95": 0.0,
            "t_stat": 0.0,
            "t_pvalue": 1.0,
            "wilcoxon_pvalue": 1.0,
        }

    t_res = stats.ttest_rel(x, y)
    try:
        w_res = stats.wilcoxon(x, y, zero_method="wilcox")
        w_p = float(w_res.pvalue)
    except ValueError:
        w_p = 1.0

    return {
        "mean_diff": float(mean_diff),
        "diff_ci95": float(ci95),
        "t_stat": float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0,
        "t_pvalue": float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0,
        "wilcoxon_pvalue": w_p if np.isfinite(w_p) else 1.0,
    }
