"""End-to-End Orchestrator for Ad-Campaign Incrementality & Causal A/B Framework."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.ab_testing import check_srm, evaluate_ab_experiment
from src.data_generator import generate_experiment_datasets
from src.power_analysis import sample_size_continuous, sample_size_proportion
from src.uplift_causal import (
    run_propensity_score_matching,
    save_causal_plots,
    train_and_evaluate_uplift_models,
)


def main() -> None:
    t0 = time.perf_counter()

    print("[1/4] Running Pre-Experiment Power & Sample Size Analysis...")
    cont_power = sample_size_continuous(baseline_mean=70.0, baseline_std=32.0, mde_absolute=2.0, alpha=0.05, power=0.80)
    prop_power = sample_size_proportion(baseline_rate=0.12, mde_absolute=0.01, alpha=0.05, power=0.80)
    print(f"      -> Continuous MDE=2.0 min needs N={cont_power.required_n_per_variant:,}/arm")
    print(f"      -> Proportion MDE=1.0 pp needs N={prop_power.required_n_per_variant:,}/arm")

    print("[2/4] Generating 120K RCT + 100K Observational Ad-Campaign Datasets...")
    bundle = generate_experiment_datasets(n_rct=120_000, n_obs=100_000, seed=42)

    print("[3/4] Running SRM Check, Hypothesis Tests & CUPED Variance Reduction...")
    ab_res = evaluate_ab_experiment(bundle.rct_df)
    # Also demonstrate SRM catch on an artificially broken 52/48 split
    rng = np.random.default_rng(42)
    broken_split = rng.binomial(1, 0.525, size=20_000)
    srm_alert = check_srm(broken_split, expected_treatment_share=0.50)

    print(f"      -> RCT SRM p-value: {ab_res.srm.p_value:.4f} (SRM Detected: {ab_res.srm.srm_detected})")
    print(f"      -> Broken Split SRM Test p-value: {srm_alert.p_value:.2e} (SRM Detected: {srm_alert.srm_detected})")
    print(
        f"      -> CUPED ATE: {ab_res.cuped.cuped_ate:.4f} (SE: {ab_res.cuped.raw_se:.4f} -> {ab_res.cuped.cuped_se:.4f}, "
        f"Variance Reduction: {ab_res.cuped.variance_reduction_pct:.2f}%)"
    )

    print("[4/4] Running Propensity Score Matching & T-Learner/X-Learner Uplift Modeling...")
    psm_res = run_propensity_score_matching(bundle.obs_df, seed=42)
    print(
        f"      -> Naive Biased Diff: {psm_res.naive_diff:.4f} | PSM ATT: {psm_res.psm_att:.4f} "
        f"| Max SMD: {psm_res.max_smd_before:.4f} -> {psm_res.max_smd_after:.4f} ({psm_res.matched_pairs:,} pairs)"
    )

    uplift_res = train_and_evaluate_uplift_models(bundle.obs_df, seed=42)
    print(
        f"      -> Qini AUC | T-Learner: {uplift_res.qini_auc_t_learner:.4f} | "
        f"X-Learner: {uplift_res.qini_auc_x_learner:.4f}"
    )
    print(
        f"      -> Simulated Net ROI | Blanket: {uplift_res.blanket_net_roi_pct:.2f}% | "
        f"Top-40% X-Learner: {uplift_res.targeted_top40_net_roi_pct:.2f}% "
        f"(+{uplift_res.incremental_roi_gain_pts:.2f} pp)"
    )

    plots = save_causal_plots(ab_res.cuped, psm_res, uplift_res, output_dir="reports/figures")

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    psm_res.balance_df.to_csv(reports_dir / "psm_covariate_balance.csv", index=False)
    uplift_res.decile_df.to_csv(reports_dir / "uplift_deciles.csv", index=False)

    elapsed = time.perf_counter() - t0
    summary = {
        "rct_users": int(len(bundle.rct_df)),
        "observational_users": int(len(bundle.obs_df)),
        "power_n_per_arm_continuous": cont_power.required_n_per_variant,
        "power_n_per_arm_proportion": prop_power.required_n_per_variant,
        "srm_clean_p_value": round(ab_res.srm.p_value, 4),
        "srm_faulty_detected": srm_alert.srm_detected,
        "welch_t_stat": ab_res.welch_t_stat,
        "welch_p_value": ab_res.welch_p_value,
        "mann_whitney_p_value": ab_res.mann_whitney_p_value,
        "chi2_conversion_p_value": ab_res.chi2_conv_p_value,
        "cuped_raw_ate": ab_res.cuped.raw_ate,
        "cuped_adjusted_ate": ab_res.cuped.cuped_ate,
        "cuped_raw_se": ab_res.cuped.raw_se,
        "cuped_adjusted_se": ab_res.cuped.cuped_se,
        "cuped_variance_reduction_pct": ab_res.cuped.variance_reduction_pct,
        "psm_naive_diff": psm_res.naive_diff,
        "psm_att": psm_res.psm_att,
        "psm_matched_pairs": psm_res.matched_pairs,
        "psm_max_smd_before": psm_res.max_smd_before,
        "psm_max_smd_after": psm_res.max_smd_after,
        "qini_auc_t_learner": uplift_res.qini_auc_t_learner,
        "qini_auc_x_learner": uplift_res.qini_auc_x_learner,
        "uplift_top30_pct": uplift_res.uplift_top30_x_learner,
        "uplift_overall_pct": uplift_res.uplift_overall_pct,
        "blanket_net_roi_pct": uplift_res.blanket_net_roi_pct,
        "targeted_top40_net_roi_pct": uplift_res.targeted_top40_net_roi_pct,
        "incremental_roi_gain_pts": uplift_res.incremental_roi_gain_pts,
        "runtime_seconds": round(elapsed, 2),
        "plots": [str(p).replace("\\", "/") for p in plots],
    }
    (reports_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCausal framework finished in {elapsed:.2f}s. Summary saved to reports/metrics_summary.json")


if __name__ == "__main__":
    main()
