"""Causal Inference & Uplift Modeling on Observational Ad-Campaign Data.

Implements:
1. Propensity Score Matching (PSM) with 1:1 caliper Nearest-Neighbors matching
   and Standardized Mean Difference (SMD) covariate balance diagnostics.
2. T-Learner CATE / Uplift model (separate outcome models per treatment arm).
3. X-Learner CATE / Uplift model (Künzel et al. 2019: propensity-weighted
   imputed treatment effect regressors).
4. Qini Curve, Qini Coefficient / Uplift AUC, Uplift@k%, and simulated
   Incremental ROI Lift vs. blanket campaign targeting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


COVARIATES = [
    "age_norm",
    "engagement_score",
    "prior_visits",
    "dma_tier",
    "is_mobile",
    "income_index",
]


@dataclass
class PSMResult:
    naive_diff: float
    psm_att: float
    matched_pairs: int
    balance_df: pd.DataFrame
    max_smd_before: float
    max_smd_after: float


@dataclass
class UpliftResult:
    qini_auc_t_learner: float
    qini_auc_x_learner: float
    qini_auc_random: float
    uplift_top30_x_learner: float
    uplift_overall_pct: float
    blanket_net_roi_pct: float
    targeted_top40_net_roi_pct: float
    incremental_roi_gain_pts: float
    qini_df: pd.DataFrame
    decile_df: pd.DataFrame


def _standardized_mean_diff(x_t: np.ndarray, x_c: np.ndarray) -> float:
    pooled_std = np.sqrt(0.5 * (np.var(x_t, ddof=1) + np.var(x_c, ddof=1)))
    if pooled_std <= 1e-12:
        return 0.0
    return float(abs(np.mean(x_t) - np.mean(x_c)) / pooled_std)


def run_propensity_score_matching(
    obs_df: pd.DataFrame,
    covariates: list[str] = COVARIATES,
    caliper: float = 0.03,
    max_eval_rows: int = 40_000,
    seed: int = 42,
) -> PSMResult:
    """Estimate ATT via Logistic Propensity Score + 1:1 Caliper Nearest-Neighbor Matching."""
    df = obs_df.sample(n=min(len(obs_df), max_eval_rows), random_state=seed).reset_index(drop=True)
    X = df[covariates].to_numpy(dtype=np.float64)
    T = df["exposed"].to_numpy(dtype=np.int64)
    Y = df["converted"].to_numpy(dtype=np.float64)

    naive_diff = float(np.mean(Y[T == 1]) - np.mean(Y[T == 0]))

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    prop_model = LogisticRegression(max_iter=500, random_state=seed)
    prop_model.fit(X_s, T)
    e_hat = np.clip(prop_model.predict_proba(X_s)[:, 1], 1e-4, 1.0 - 1e-4)
    logit_e = np.log(e_hat / (1.0 - e_hat))

    treated_idx = np.where(T == 1)[0]
    control_idx = np.where(T == 0)[0]

    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(logit_e[control_idx].reshape(-1, 1))
    distances, indices = nn.kneighbors(logit_e[treated_idx].reshape(-1, 1))

    caliper_logit = caliper * np.std(logit_e) * 4.0
    keep = distances.ravel() <= caliper_logit
    matched_t = treated_idx[keep]
    matched_c = control_idx[indices.ravel()[keep]]

    psm_att = float(np.mean(Y[matched_t] - Y[matched_c]))

    balance_rows: list[dict] = []
    for col in covariates:
        vals = df[col].to_numpy(dtype=np.float64)
        smd_before = _standardized_mean_diff(vals[T == 1], vals[T == 0])
        smd_after = _standardized_mean_diff(vals[matched_t], vals[matched_c])
        balance_rows.append(
            {
                "covariate": col,
                "smd_before": round(smd_before, 4),
                "smd_after": round(smd_after, 4),
            }
        )

    balance_df = pd.DataFrame(balance_rows)
    return PSMResult(
        naive_diff=round(naive_diff, 5),
        psm_att=round(psm_att, 5),
        matched_pairs=int(len(matched_t)),
        balance_df=balance_df,
        max_smd_before=round(float(balance_df["smd_before"].max()), 4),
        max_smd_after=round(float(balance_df["smd_after"].max()), 4),
    )


def _make_regressor(seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=seed,
        verbose=-1,
    )


def compute_qini_curve(
    y: np.ndarray,
    t: np.ndarray,
    uplift_pred: np.ndarray,
    propensity: np.ndarray | None = None,
    n_bins: int = 20,
) -> tuple[pd.DataFrame, float]:
    """Compute IPW-debiased cumulative Qini uplift curve and normalized Qini AUC."""
    order = np.argsort(-uplift_pred)
    y_ord = y[order]
    t_ord = t[order]
    if propensity is not None:
        e_ord = np.clip(propensity[order], 0.05, 0.95)
        w_t = t_ord / e_ord
        w_c = (1.0 - t_ord) / (1.0 - e_ord)
    else:
        w_t = t_ord.astype(np.float64)
        w_c = (1.0 - t_ord).astype(np.float64)

    n = len(y_ord)
    cum_wt = np.cumsum(w_t)
    cum_wc = np.cumsum(w_c)
    cum_ywt = np.cumsum(y_ord * w_t)
    cum_ywc = np.cumsum(y_ord * w_c)

    with np.errstate(divide="ignore", invalid="ignore"):
        # Hajek-normalized IPW incremental conversions scaled to population size
        rate_t = np.where(cum_wt > 0, cum_ywt / cum_wt, 0.0)
        rate_c = np.where(cum_wc > 0, cum_ywc / cum_wc, 0.0)
        k_idx = np.arange(1, n + 1, dtype=np.float64)
        qini_vals = (rate_t - rate_c) * k_idx

    total_inc = qini_vals[-1]

    sample_idx = np.linspace(0, n - 1, n_bins + 1, dtype=int)
    fracs = (sample_idx + 1) / n
    model_qini = qini_vals[sample_idx]
    random_qini = fracs * total_inc

    # Normalize Qini AUC over random baseline (area between model Qini and random diagonal)
    qini_auc = float(np.trapezoid(model_qini - random_qini, fracs) / max(abs(total_inc), 1.0))

    curve_df = pd.DataFrame(
        {
            "population_fraction": np.round(fracs, 4),
            "model_qini": np.round(model_qini, 2),
            "random_qini": np.round(random_qini, 2),
        }
    )
    return curve_df, qini_auc


def train_and_evaluate_uplift_models(
    obs_df: pd.DataFrame,
    covariates: list[str] = COVARIATES,
    ad_cost_per_user: float = 1.40,
    conversion_value_usd: float = 42.0,
    seed: int = 42,
) -> UpliftResult:
    """Train T-Learner & X-Learner on observational data and evaluate Qini & ROI lift."""
    train_df, test_df = train_test_split(obs_df, test_size=0.30, random_state=seed, stratify=obs_df["exposed"])

    X_tr = train_df[covariates].to_numpy(dtype=np.float64)
    T_tr = train_df["exposed"].to_numpy(dtype=np.int64)
    Y_tr = train_df["converted"].to_numpy(dtype=np.float64)

    X_te = test_df[covariates].to_numpy(dtype=np.float64)
    T_te = test_df["exposed"].to_numpy(dtype=np.int64)
    Y_te = test_df["converted"].to_numpy(dtype=np.float64)

    # Propensity model e(x) = P(T=1 | X)
    scaler = StandardScaler()
    prop_clf = LogisticRegression(max_iter=500, random_state=seed)
    prop_clf.fit(scaler.fit_transform(X_tr), T_tr)
    e_tr = np.clip(prop_clf.predict_proba(scaler.transform(X_tr))[:, 1], 0.05, 0.95)
    e_te = np.clip(prop_clf.predict_proba(scaler.transform(X_te))[:, 1], 0.05, 0.95)

    # Stage 1 (shared by T-Learner & X-Learner): mu_0(x), mu_1(x)
    mu0 = _make_regressor(seed)
    mu1 = _make_regressor(seed + 1)
    mu0.fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])
    mu1.fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])

    # T-Learner CATE
    tau_t_test = mu1.predict(X_te) - mu0.predict(X_te)

    # Stage 2 (X-Learner): imputed treatment effects D^1 and D^0
    d1 = Y_tr[T_tr == 1] - mu0.predict(X_tr[T_tr == 1])
    d0 = mu1.predict(X_tr[T_tr == 0]) - Y_tr[T_tr == 0]

    tau1_model = _make_regressor(seed + 2)
    tau0_model = _make_regressor(seed + 3)
    tau1_model.fit(X_tr[T_tr == 1], d1)
    tau0_model.fit(X_tr[T_tr == 0], d0)

    # Stage 3 (X-Learner): propensity-weighted combination
    tau_x_test = e_te * tau0_model.predict(X_te) + (1.0 - e_te) * tau1_model.predict(X_te)

    # Evaluate IPW-debiased Qini curves on holdout test set
    qini_t_df, qini_auc_t = compute_qini_curve(Y_te, T_te, tau_t_test, propensity=e_te)
    qini_x_df, qini_auc_x = compute_qini_curve(Y_te, T_te, tau_x_test, propensity=e_te)

    # Merge Qini dataframe for plotting
    qini_df = qini_x_df.rename(columns={"model_qini": "x_learner_qini"}).copy()
    qini_df["t_learner_qini"] = qini_t_df["model_qini"]

    # Decile uplift & simulated ROI using true_cate on holdout test set
    eval_df = test_df[["converted", "exposed", "true_cate"]].copy()
    eval_df["pred_uplift_x"] = tau_x_test
    eval_df["decile"] = pd.qcut(eval_df["pred_uplift_x"], q=10, labels=False, duplicates="drop")
    eval_df["decile_rank"] = 10 - eval_df["decile"]  # 1 = highest predicted uplift

    decile_df = (
        eval_df.groupby("decile_rank", as_index=False)
        .agg(
            n_users=("true_cate", "count"),
            mean_pred_uplift=("pred_uplift_x", "mean"),
            mean_true_cate=("true_cate", "mean"),
        )
        .sort_values("decile_rank")
        .reset_index(drop=True)
    )

    top30_cutoff = np.quantile(tau_x_test, 0.70)
    uplift_top30 = float(eval_df.loc[eval_df["pred_uplift_x"] >= top30_cutoff, "true_cate"].mean() * 100.0)
    uplift_overall = float(eval_df["true_cate"].mean() * 100.0)

    # Simulated ROI comparison: Blanket targeting vs. Top-40% X-Learner targeting
    blanket_rev = float(eval_df["true_cate"].sum() * conversion_value_usd)
    blanket_cost = float(len(eval_df) * ad_cost_per_user)
    blanket_roi = (blanket_rev - blanket_cost) / blanket_cost * 100.0

    top40_cutoff = np.quantile(tau_x_test, 0.60)
    top40_df = eval_df[eval_df["pred_uplift_x"] >= top40_cutoff]
    top40_rev = float(top40_df["true_cate"].sum() * conversion_value_usd)
    top40_cost = float(len(top40_df) * ad_cost_per_user)
    top40_roi = (top40_rev - top40_cost) / top40_cost * 100.0

    return UpliftResult(
        qini_auc_t_learner=round(qini_auc_t, 4),
        qini_auc_x_learner=round(qini_auc_x, 4),
        qini_auc_random=0.0,
        uplift_top30_x_learner=round(uplift_top30, 2),
        uplift_overall_pct=round(uplift_overall, 2),
        blanket_net_roi_pct=round(blanket_roi, 2),
        targeted_top40_net_roi_pct=round(top40_roi, 2),
        incremental_roi_gain_pts=round(top40_roi - blanket_roi, 2),
        qini_df=qini_df,
        decile_df=decile_df,
    )


def save_causal_plots(
    cuped_res,
    psm_res: PSMResult,
    uplift_res: UpliftResult,
    output_dir: str | Path = "reports/figures",
) -> list[Path]:
    """Save publication-quality diagnostic plots for CUPED, PSM balance, and Uplift Qini."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[Path] = []

    # 1. CUPED CI & SE comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    methods = ["Raw A/B Estimator", "CUPED Variance-Reduced"]
    ates = [cuped_res.raw_ate, cuped_res.cuped_ate]
    errors = [1.96 * cuped_res.raw_se, 1.96 * cuped_res.cuped_se]
    y_pos = np.arange(len(methods))
    ax.errorbar(ates, y_pos, xerr=errors, fmt="o", color="#2563EB", ecolor="#1E40AF", elinewidth=3, capsize=7, markersize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods)
    ax.set_xlabel("Estimated Treatment Lift (Watch Minutes / User, 95% CI)")
    ax.set_title(f"CUPED Variance Reduction: {cuped_res.variance_reduction_pct:.1f}% Variance Shrinkage")
    fig.tight_layout()
    p1 = out / "cuped_variance_reduction.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1)

    # 2. PSM Covariate Balance Love Plot (SMD Before vs After)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    bal = psm_res.balance_df.sort_values("smd_before", ascending=True)
    ax.scatter(bal["smd_before"], bal["covariate"], label="Before Matching (Confounded)", color="#DC2626", s=85)
    ax.scatter(bal["smd_after"], bal["covariate"], label="After 1:1 Caliper PSM", color="#16A34A", s=85)
    ax.axvline(0.10, color="#6B7280", linestyle="--", linewidth=1.3, label="Balance Threshold (SMD = 0.10)")
    ax.set_xlabel("Absolute Standardized Mean Difference (SMD)")
    ax.set_title("Propensity Score Matching Covariate Balance (Love Plot)")
    ax.legend(frameon=True)
    fig.tight_layout()
    p2 = out / "psm_covariate_balance.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    saved.append(p2)

    # 3. Qini Uplift Curve & Decile CATE Validation
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    qdf = uplift_res.qini_df
    axes[0].plot(qdf["population_fraction"] * 100, qdf["x_learner_qini"], label=f"X-Learner (Qini AUC={uplift_res.qini_auc_x_learner:.3f})", color="#2563EB", linewidth=2.2)
    axes[0].plot(qdf["population_fraction"] * 100, qdf["t_learner_qini"], label=f"T-Learner (Qini AUC={uplift_res.qini_auc_t_learner:.3f})", color="#F59E0B", linewidth=1.8, linestyle="--")
    axes[0].plot(qdf["population_fraction"] * 100, qdf["random_qini"], label="Random Targeting", color="#9CA3AF", linestyle=":")
    axes[0].set_title("Cumulative Qini Uplift Curve")
    axes[0].set_xlabel("% of Population Targeted")
    axes[0].set_ylabel("Cumulative Incremental Conversions")
    axes[0].legend(frameon=True)

    ddf = uplift_res.decile_df
    sns.barplot(data=ddf, x="decile_rank", y="mean_true_cate", hue="decile_rank", palette="viridis_r", legend=False, ax=axes[1])
    axes[1].set_title("True Incremental Lift (CATE) by X-Learner Uplift Decile")
    axes[1].set_xlabel("Predicted Uplift Decile (1 = Top Persuadables)")
    axes[1].set_ylabel("Mean True Conversion Lift")

    fig.tight_layout()
    p3 = out / "qini_uplift_curve.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    saved.append(p3)

    return saved
