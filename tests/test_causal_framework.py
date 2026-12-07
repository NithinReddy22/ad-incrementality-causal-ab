"""Tests for Power Analysis, SRM, CUPED, PSM, and T/X-Learner Uplift."""

from __future__ import annotations

import numpy as np

from src.ab_testing import apply_cuped, check_srm, evaluate_ab_experiment
from src.data_generator import generate_experiment_datasets
from src.power_analysis import sample_size_continuous, sample_size_proportion
from src.uplift_causal import run_propensity_score_matching, train_and_evaluate_uplift_models


def test_power_calculations() -> None:
    cont = sample_size_continuous(baseline_mean=50.0, baseline_std=20.0, mde_absolute=2.0)
    prop = sample_size_proportion(baseline_rate=0.10, mde_absolute=0.01)
    assert 1500 < cont.required_n_per_variant < 1700
    assert 14000 < prop.required_n_per_variant < 15500


def test_srm_and_cuped_variance_reduction() -> None:
    rng = np.random.default_rng(123)
    bad_split = rng.binomial(1, 0.54, size=10_000)
    srm_bad = check_srm(bad_split, expected_treatment_share=0.50)
    assert srm_bad.srm_detected is True

    bundle = generate_experiment_datasets(n_rct=20_000, n_obs=15_000, seed=123)
    ab_res = evaluate_ab_experiment(bundle.rct_df)
    assert ab_res.srm.srm_detected is False
    assert ab_res.cuped.variance_reduction_pct > 20.0
    assert ab_res.cuped.cuped_se < ab_res.cuped.raw_se


def test_psm_and_uplift_learners() -> None:
    bundle = generate_experiment_datasets(n_rct=5_000, n_obs=25_000, seed=99)
    psm = run_propensity_score_matching(bundle.obs_df, max_eval_rows=15_000, seed=99)
    assert psm.max_smd_after < psm.max_smd_before
    assert psm.max_smd_after < 0.10

    uplift = train_and_evaluate_uplift_models(bundle.obs_df, seed=99)
    assert uplift.qini_auc_x_learner > 0.0
    assert uplift.targeted_top40_net_roi_pct > uplift.blanket_net_roi_pct
