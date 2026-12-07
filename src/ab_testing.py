"""A/B Experimentation Diagnostics: SRM Check, Hypothesis Tests & CUPED."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest


@dataclass
class SRMResult:
    n_control: int
    n_treatment: int
    expected_ratio_treatment: float
    observed_ratio_treatment: float
    chi2_stat: float
    p_value: float
    srm_detected: bool


@dataclass
class CUPEDResult:
    raw_ate: float
    raw_se: float
    raw_p_value: float
    raw_ci_95: tuple[float, float]
    cuped_ate: float
    cuped_se: float
    cuped_p_value: float
    cuped_ci_95: tuple[float, float]
    theta: float
    pre_post_corr: float
    variance_reduction_pct: float


@dataclass
class ExperimentSuiteResult:
    srm: SRMResult
    welch_t_stat: float
    welch_p_value: float
    mann_whitney_u: float
    mann_whitney_p_value: float
    conversion_control: float
    conversion_treatment: float
    chi2_conv_stat: float
    chi2_conv_p_value: float
    ztest_conv_p_value: float
    cuped: CUPEDResult


def check_srm(
    treatment: np.ndarray,
    expected_treatment_share: float = 0.50,
    alpha: float = 0.001,
) -> SRMResult:
    """Detect Sample Ratio Mismatch using Chi-Square Goodness-of-Fit."""
    n_total = len(treatment)
    n_treat = int(np.sum(treatment == 1))
    n_ctrl = n_total - n_treat
    expected = np.array([n_total * (1.0 - expected_treatment_share), n_total * expected_treatment_share])
    observed = np.array([n_ctrl, n_treat])
    chi2_stat, p_val = stats.chisquare(f_obs=observed, f_exp=expected)
    return SRMResult(
        n_control=n_ctrl,
        n_treatment=n_treat,
        expected_ratio_treatment=expected_treatment_share,
        observed_ratio_treatment=round(n_treat / n_total, 5),
        chi2_stat=round(float(chi2_stat), 4),
        p_value=float(p_val),
        srm_detected=bool(p_val < alpha),
    )


def apply_cuped(
    y: np.ndarray,
    x_pre: np.ndarray,
    treatment: np.ndarray,
) -> CUPEDResult:
    """Apply CUPED (Controlled-experiment Using Pre-Experiment Data) variance reduction.

    Y_cuped = Y - theta * (X - E[X]), where theta = Cov(Y, X) / Var(X)
    pooled across both variants to preserve unbiasedness of ATE.
    """
    treat_mask = treatment == 1
    ctrl_mask = ~treat_mask

    y_t, y_c = y[treat_mask], y[ctrl_mask]
    raw_ate = float(np.mean(y_t) - np.mean(y_c))
    raw_var_diff = float(np.var(y_t, ddof=1) / len(y_t) + np.var(y_c, ddof=1) / len(y_c))
    raw_se = float(np.sqrt(raw_var_diff))
    _, raw_p = stats.ttest_ind(y_t, y_c, equal_var=False)
    raw_ci = (raw_ate - 1.96 * raw_se, raw_ate + 1.96 * raw_se)

    var_x = float(np.var(x_pre, ddof=1))
    cov_xy = float(np.cov(y, x_pre, ddof=1)[0, 1])
    theta = cov_xy / var_x if var_x > 0 else 0.0
    corr = float(np.corrcoef(y, x_pre)[0, 1]) if var_x > 0 else 0.0

    y_cuped = y - theta * (x_pre - np.mean(x_pre))
    yc_t, yc_c = y_cuped[treat_mask], y_cuped[ctrl_mask]
    cuped_ate = float(np.mean(yc_t) - np.mean(yc_c))
    cuped_var_diff = float(np.var(yc_t, ddof=1) / len(yc_t) + np.var(yc_c, ddof=1) / len(yc_c))
    cuped_se = float(np.sqrt(cuped_var_diff))
    _, cuped_p = stats.ttest_ind(yc_t, yc_c, equal_var=False)
    cuped_ci = (cuped_ate - 1.96 * cuped_se, cuped_ate + 1.96 * cuped_se)

    var_reduction_pct = (1.0 - cuped_var_diff / raw_var_diff) * 100.0 if raw_var_diff > 0 else 0.0

    return CUPEDResult(
        raw_ate=round(raw_ate, 4),
        raw_se=round(raw_se, 4),
        raw_p_value=float(raw_p),
        raw_ci_95=(round(raw_ci[0], 4), round(raw_ci[1], 4)),
        cuped_ate=round(cuped_ate, 4),
        cuped_se=round(cuped_se, 4),
        cuped_p_value=float(cuped_p),
        cuped_ci_95=(round(cuped_ci[0], 4), round(cuped_ci[1], 4)),
        theta=round(theta, 4),
        pre_post_corr=round(corr, 4),
        variance_reduction_pct=round(var_reduction_pct, 2),
    )


def evaluate_ab_experiment(rct_df: pd.DataFrame) -> ExperimentSuiteResult:
    """Run full diagnostic & hypothesis test suite on an A/B experiment dataframe."""
    treat = rct_df["treatment"].to_numpy()
    y_watch = rct_df["post_watch_minutes"].to_numpy(dtype=np.float64)
    x_pre = rct_df["pre_watch_minutes"].to_numpy(dtype=np.float64)
    conv = rct_df["converted"].to_numpy(dtype=np.int64)

    srm = check_srm(treat, expected_treatment_share=0.50)

    y_t = y_watch[treat == 1]
    y_c = y_watch[treat == 0]
    t_stat, t_p = stats.ttest_ind(y_t, y_c, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(y_t, y_c, alternative="two-sided")

    # Binary conversion tests: Chi-Square contingency + Two-Proportion Z-test
    c_t = conv[treat == 1]
    c_c = conv[treat == 0]
    contingency = np.array(
        [
            [int(np.sum(c_c == 1)), int(np.sum(c_c == 0))],
            [int(np.sum(c_t == 1)), int(np.sum(c_t == 0))],
        ]
    )
    chi2_conv, chi2_p, _, _ = stats.chi2_contingency(contingency)
    _, z_p = proportions_ztest(
        count=np.array([int(np.sum(c_t)), int(np.sum(c_c))]),
        nobs=np.array([len(c_t), len(c_c)]),
    )

    cuped = apply_cuped(y=y_watch, x_pre=x_pre, treatment=treat)

    return ExperimentSuiteResult(
        srm=srm,
        welch_t_stat=round(float(t_stat), 4),
        welch_p_value=float(t_p),
        mann_whitney_u=float(u_stat),
        mann_whitney_p_value=float(u_p),
        conversion_control=round(float(np.mean(c_c)), 5),
        conversion_treatment=round(float(np.mean(c_t)), 5),
        chi2_conv_stat=round(float(chi2_conv), 4),
        chi2_conv_p_value=float(chi2_p),
        ztest_conv_p_value=float(z_p),
        cuped=cuped,
    )
