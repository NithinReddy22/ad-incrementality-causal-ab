"""Statistical Power Analysis & Sample Size Planning Toolkit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from statsmodels.stats.power import NormalIndPower, TTestIndPower


@dataclass
class PowerSampleResult:
    metric_type: str
    baseline_value: float
    mde_absolute: float
    alpha: float
    power: float
    required_n_per_variant: int
    total_sample_size: int


def sample_size_continuous(
    baseline_mean: float,
    baseline_std: float,
    mde_absolute: float,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
) -> PowerSampleResult:
    """Compute required sample size per arm for a two-sample continuous metric."""
    effect_size = abs(mde_absolute) / baseline_std
    analysis = TTestIndPower()
    n_ctrl = int(np.ceil(analysis.solve_power(effect_size=effect_size, alpha=alpha, power=power, ratio=ratio)))
    n_treat = int(np.ceil(n_ctrl * ratio))
    return PowerSampleResult(
        metric_type="continuous",
        baseline_value=baseline_mean,
        mde_absolute=mde_absolute,
        alpha=alpha,
        power=power,
        required_n_per_variant=n_ctrl,
        total_sample_size=n_ctrl + n_treat,
    )


def sample_size_proportion(
    baseline_rate: float,
    mde_absolute: float,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
) -> PowerSampleResult:
    """Compute required sample size per arm for a two-proportion conversion test."""
    p1 = baseline_rate
    p2 = np.clip(baseline_rate + mde_absolute, 1e-6, 1.0 - 1e-6)
    # Cohen's h effect size
    h = 2.0 * (np.arcsin(np.sqrt(p2)) - np.arcsin(np.sqrt(p1)))
    analysis = NormalIndPower()
    n_ctrl = int(np.ceil(analysis.solve_power(effect_size=abs(h), alpha=alpha, power=power, ratio=ratio)))
    n_treat = int(np.ceil(n_ctrl * ratio))
    return PowerSampleResult(
        metric_type="proportion",
        baseline_value=baseline_rate,
        mde_absolute=mde_absolute,
        alpha=alpha,
        power=power,
        required_n_per_variant=n_ctrl,
        total_sample_size=n_ctrl + n_treat,
    )


def mde_sensitivity_curve(
    baseline_std: float,
    sample_sizes: list[int],
    alpha: float = 0.05,
    power: float = 0.80,
) -> list[dict[str, float]]:
    """Compute Minimum Detectable Effect across candidate per-arm sample sizes."""
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    rows: list[dict[str, float]] = []
    for n in sample_sizes:
        mde = (z_alpha + z_beta) * baseline_std * np.sqrt(2.0 / n)
        rows.append({"n_per_arm": float(n), "mde_absolute": round(float(mde), 4)})
    return rows
