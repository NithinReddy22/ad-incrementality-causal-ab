# Ad-Campaign Incrementality & A/B Testing Framework (Causal Inference)

A statistical experimentation, **CUPED variance reduction**, **Propensity Score Matching (PSM)**, and **Uplift Modeling (T-Learner & X-Learner)** framework built with **SciPy**, **Statsmodels**, **Scikit-Learn**, and **LightGBM** to quantify true incremental ad lift across both randomized experiments and confounded observational data.

> **Why Synthetic Data?** A controlled data-generating process (with known selection bias/confounding mechanisms and ground-truth individual counterfactual treatment effects $\tau(x)$) was intentionally used so we can mathematically verify CUPED variance shrinkage, PSM covariate debiasing, and CATE/Qini uplift recovery—turning counterfactual unobservability into a rigorous validation benchmark.

![PSM Covariate Balance Love Plot](reports/figures/psm_covariate_balance.png)
![Qini Uplift Curve & Decile Validation](reports/figures/qini_uplift_curve.png)
![CUPED Variance Reduction](reports/figures/cuped_variance_reduction.png)

---

## Key Measured Results & Resume Metrics

| Capability | Measured Result |
|---|---|
| **Dataset Scale** | **120,000** RCT users + **100,000** observational ad-exposure users (`2.80s` end-to-end runtime) |
| **CUPED Variance Reduction** | Reduced ATE standard error from `0.1973` → `0.1280` (**57.95% variance reduction**) while preserving unbiased ATE (`2.5158` min) |
| **SRM Guardrail Detection** | Clean RCT split passes (`p = 0.3647`); skewed 52.5/47.5 split flagged automatically (`p = 3.63e-11`) |
| **PSM Debiasing & Balance** | Reduced max covariate Standardized Mean Difference (SMD) from `0.4251` → **`0.0120`** across `24,419` matched pairs (debiased ATT `0.1023` vs. naive `0.1508`) |
| **Uplift Modeling (Qini & ROI)** | **X-Learner Qini AUC = `0.1238`** (vs. T-Learner `0.0781`); targeting top-40% persuadables boosted net ROI from `191.53%` → **`325.69%`** (**`+134.15 pp`** lift) |

---

## Core Modules

1. **Power Analysis & Sample Size Planning ([`src/power_analysis.py`](src/power_analysis.py))**
   - Parametric sample size calculators for continuous metrics (`TTestIndPower`) and conversion rates (`NormalIndPower` with Cohen's $h$), plus MDE sensitivity curves.
   - Example: Detecting a `2.0` minute watch-time lift ($\sigma = 32.0$, $\alpha = 0.05$, $80\%$ power) requires `4,020` users/arm; a `1.0 pp` conversion lift from `12%` requires `17,164` users/arm.
2. **Experiment Diagnostics, Hypothesis Testing & CUPED ([`src/ab_testing.py`](src/ab_testing.py))**
   - **Sample Ratio Mismatch (SRM):** Chi-square goodness-of-fit guardrail (`p < 0.001`).
   - **Parametric & Non-Parametric Tests:** Welch's $t$-test (`t = 13.45`, `p = 3.51e-41`), Mann-Whitney $U$ (`p = 7.23e-42`), and Pearson $\chi^2$ / two-proportion $Z$-test for conversions (`p = 1.22e-57`).
   - **CUPED Variance Reduction:** $\hat{Y}_{\text{CUPED}} = Y - \theta (X - \bar{X})$ with $\theta = \frac{\text{Cov}(Y, X)}{\text{Var}(X)}$, shrinking variance by **57.95%**.
3. **Observational Causal Inference & Uplift Modeling ([`src/uplift_causal.py`](src/uplift_causal.py))**
   - **Propensity Score Matching (PSM):** Logistic propensity scoring + 1:1 caliper nearest-neighbor matching on logit propensity scores, achieving max SMD **`0.0120`** (`< 0.10` balance threshold).
   - **T-Learner & X-Learner (Künzel et al., 2019):** Estimates heterogeneous Conditional Average Treatment Effects (CATE) using LightGBM base learners and propensity-weighted imputed treatment effects $\hat{\tau}_X(x) = \hat{e}(x)\hat{\tau}_0(x) + (1-\hat{e}(x))\hat{\tau}_1(x)$.
   - **IPW-Debiased Qini Curve & ROI Simulation:** Top-30% persuadables achieved **`14.94%`** conversion lift vs. `9.72%` population average, increasing simulated campaign Net ROI by **`+134.15 pp`**.

---

## Quickstart

```bash
pip install -r requirements.txt
python run_framework.py
pytest -v
```
