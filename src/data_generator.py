"""Synthetic Experimentation & Observational Ad-Campaign Data Generator.

Produces:
1. A 120,000-user Randomized Controlled Trial (RCT) dataset with strong
   pre-experiment covariate correlation (for CUPED validation).
2. A 100,000-user Observational Ad-Exposure dataset with realistic selection
   bias (confounding) and heterogeneous treatment effects (CATE) across
   user segments (Persuadables, Sure Things, Lost Causes, Sleeping Dogs).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DatasetsBundle:
    rct_df: pd.DataFrame
    obs_df: pd.DataFrame


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def generate_experiment_datasets(
    n_rct: int = 120_000,
    n_obs: int = 100_000,
    seed: int = 42,
) -> DatasetsBundle:
    """Generate both RCT (A/B) and Observational (Causal/Uplift) datasets."""
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Randomized Controlled Trial (RCT) Dataset (N = 120,000)
    # ------------------------------------------------------------------
    pre_watch = rng.gamma(shape=4.0, scale=18.0, size=n_rct)  # mean ~72 min/week
    user_tier = rng.choice([0, 1, 2], size=n_rct, p=[0.45, 0.35, 0.20])
    is_ctv = rng.binomial(1, 0.58, size=n_rct)
    treatment_rct = rng.binomial(1, 0.50, size=n_rct)

    # Post-experiment watch time strongly correlated with pre_watch (~30-35% R^2 -> CUPED)
    true_lift_minutes = 2.60
    noise_rct = rng.normal(0.0, 22.0, size=n_rct)
    post_watch = (
        16.0
        + 0.72 * pre_watch
        + 4.5 * user_tier
        + 3.0 * is_ctv
        + treatment_rct * true_lift_minutes
        + noise_rct
    )
    post_watch = np.maximum(post_watch, 0.0)

    # Binary conversion / tune-in outcome
    base_logit = -2.25 + 0.012 * pre_watch + 0.18 * user_tier + 0.22 * treatment_rct
    converted_rct = rng.binomial(1, _sigmoid(base_logit))

    rct_df = pd.DataFrame(
        {
            "user_id": np.arange(1, n_rct + 1),
            "treatment": treatment_rct,
            "pre_watch_minutes": np.round(pre_watch, 2),
            "post_watch_minutes": np.round(post_watch, 2),
            "user_tier": user_tier,
            "is_ctv_device": is_ctv,
            "converted": converted_rct,
        }
    )

    # ------------------------------------------------------------------
    # 2. Observational Marketing Campaign Dataset (N = 100,000)
    # ------------------------------------------------------------------
    age_norm = rng.normal(0.0, 1.0, size=n_obs)  # standardized age
    engagement_score = rng.beta(2.2, 2.5, size=n_obs)  # [0, 1]
    prior_visits = rng.poisson(lam=6.0 + 8.0 * engagement_score, size=n_obs)
    dma_tier = rng.choice([0, 1, 2], size=n_obs, p=[0.30, 0.45, 0.25])  # 2=Top DMA
    is_mobile = rng.binomial(1, 0.62, size=n_obs)
    income_index = rng.normal(0.0, 1.0, size=n_obs)

    # Confounded treatment assignment (selection bias: engaged/top-DMA users exposed more)
    propensity_logit = (
        -0.95
        + 1.65 * engagement_score
        + 0.06 * prior_visits
        + 0.35 * (dma_tier == 2)
        - 0.28 * age_norm
        + 0.20 * income_index
    )
    true_propensity = _sigmoid(propensity_logit)
    exposed = rng.binomial(1, true_propensity)

    # True Heterogeneous Treatment Effect (CATE) on conversion
    # Strong Persuadables: mid engagement + mobile; Sleeping Dogs: high prior visits or older non-mobile
    true_cate_prob = (
        0.015
        + 0.135 * np.exp(-((engagement_score - 0.52) ** 2) / 0.06)
        - 0.075 * (age_norm > 0.85).astype(float)
        + 0.045 * is_mobile
        - 0.055 * (prior_visits > 12).astype(float)
    )

    baseline_prob = _sigmoid(
        -2.30
        + 1.45 * engagement_score
        + 0.07 * prior_visits
        + 0.25 * income_index
        + 0.15 * (dma_tier == 2)
    )
    outcome_prob = np.clip(baseline_prob + exposed * true_cate_prob, 0.005, 0.995)
    obs_converted = rng.binomial(1, outcome_prob)

    # Spend & LTV ($42 per incremental conversion, $1.40 ad serving cost per exposed user)
    revenue_usd = obs_converted * rng.gamma(shape=10.0, scale=4.2, size=n_obs)

    obs_df = pd.DataFrame(
        {
            "user_id": np.arange(1, n_obs + 1),
            "exposed": exposed,
            "age_norm": np.round(age_norm, 4),
            "engagement_score": np.round(engagement_score, 4),
            "prior_visits": prior_visits,
            "dma_tier": dma_tier,
            "is_mobile": is_mobile,
            "income_index": np.round(income_index, 4),
            "true_propensity": np.round(true_propensity, 4),
            "true_cate": np.round(true_cate_prob, 5),
            "converted": obs_converted,
            "revenue_usd": np.round(revenue_usd, 2),
        }
    )

    return DatasetsBundle(rct_df=rct_df, obs_df=obs_df)
