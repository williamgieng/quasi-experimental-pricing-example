"""
Measuring Price Changes When A/B Testing Isn't an Option
========================================================

End-to-end implementation of difference-in-differences, synthetic control,
and regression discontinuity design on a synthetic subscription pricing
dataset with absorbing churn and proper at-risk denominators.

Run this script to reproduce all results and figures from the article.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.optimize import minimize

# Reproducibility
RNG = np.random.default_rng(42)

# Configuration
N_CUSTOMERS = 50_000
N_WEEKS = 52
TREATMENT_WEEK = 26
TREATED_REGION = "West"
TENURE_CUTOFF = 12
TRUE_EFFECT = 0.006  # weekly hazard lift for treated customers

REGIONS = ["West", "Central", "Northeast", "Southeast", "Mountain"]
REGION_BASELINE = {
    "West": 0.018, "Central": 0.020, "Northeast": 0.017,
    "Southeast": 0.022, "Mountain": 0.019,
}

plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def simulate_survival():
    """Simulate a subscription panel where churn is absorbing."""
    customers = pd.DataFrame({
        "customer_id": np.arange(N_CUSTOMERS),
        "region": RNG.choice(REGIONS, size=N_CUSTOMERS),
        "tenure_months": RNG.uniform(1, 48, size=N_CUSTOMERS),
    })

    regions_arr = customers["region"].values
    tenures_arr = customers["tenure_months"].values
    base_hazards = np.array([REGION_BASELINE[r] for r in regions_arr])
    # Smooth tenure effect: senior customers churn less (realistic for subscriptions)
    tenure_effect = -0.006 * np.log1p(tenures_arr) / np.log1p(48)

    weeks_arr = np.arange(N_WEEKS)
    season = 0.002 * np.sin(2 * np.pi * weeks_arr / 52)

    is_eligible = (regions_arr == TREATED_REGION) & (tenures_arr >= TENURE_CUTOFF)
    treated_matrix = np.zeros((N_CUSTOMERS, N_WEEKS), dtype=bool)
    treated_matrix[is_eligible, TREATMENT_WEEK:] = True

    hazard_matrix = (base_hazards[:, None]
                     + tenure_effect[:, None]
                     + season[None, :]
                     + TRUE_EFFECT * treated_matrix.astype(float))
    hazard_matrix = np.clip(hazard_matrix, 0.001, 0.20)

    draws = RNG.uniform(size=(N_CUSTOMERS, N_WEEKS))
    would_churn = draws < hazard_matrix

    has_churn = would_churn.any(axis=1)
    first_churn = np.where(has_churn, np.argmax(would_churn, axis=1), N_WEEKS)

    weeks_grid = np.arange(N_WEEKS)
    at_risk = first_churn[:, None] >= weeks_grid[None, :]

    actual_churn = np.zeros((N_CUSTOMERS, N_WEEKS), dtype=bool)
    actual_churn[has_churn, first_churn[has_churn]] = True

    panel = pd.DataFrame({
        "customer_id": np.repeat(np.arange(N_CUSTOMERS), N_WEEKS),
        "week": np.tile(weeks_arr, N_CUSTOMERS),
        "region": np.repeat(regions_arr, N_WEEKS),
        "tenure_months": np.repeat(tenures_arr, N_WEEKS),
        "exposed": treated_matrix.flatten(),
        "at_risk": at_risk.flatten(),
        "churned": actual_churn.flatten(),
    })
    panel = panel[panel["at_risk"]].drop(columns=["at_risk"]).reset_index(drop=True)

    return panel, customers, first_churn, has_churn


def aggregate_weekly_hazard(panel, group_col="region"):
    return (panel.groupby([group_col, "week"], as_index=False)
                 .agg(churn_rate=("churned", "mean"),
                      at_risk=("customer_id", "count")))


def run_did(weekly, treated_region=TREATED_REGION):
    df = weekly.copy()
    df["post"] = (df["week"] >= TREATMENT_WEEK).astype(int)
    df["treated_region"] = (df["region"] == treated_region).astype(int)
    df["did"] = df["post"] * df["treated_region"]
    return smf.wls("churn_rate ~ post + treated_region + did",
                   data=df, weights=df["at_risk"]).fit(
        cov_type="cluster", cov_kwds={"groups": df["region"]})


def fit_synthetic_control(weekly, treated_region=TREATED_REGION):
    pre = weekly[weekly["week"] < TREATMENT_WEEK]
    pre_wide = pre.pivot(index="week", columns="region", values="churn_rate")
    target = pre_wide[treated_region].values
    donors = pre_wide.drop(columns=[treated_region])
    n = donors.shape[1]
    res = minimize(lambda w: np.sum((target - donors.values @ w) ** 2),
                   np.ones(n) / n, bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return pd.Series(res.x, index=donors.columns)


def synthetic_control_gap(weekly, weights, treated_region=TREATED_REGION):
    full_wide = weekly.pivot(index="week", columns="region", values="churn_rate")
    synthetic = (full_wide.drop(columns=[treated_region]) * weights).sum(axis=1)
    return full_wide[treated_region] - synthetic, synthetic, full_wide[treated_region]


def prepare_rdd_data(panel, customers):
    at_treatment = panel[(panel["region"] == TREATED_REGION)
                         & (panel["week"] == TREATMENT_WEEK)]["customer_id"].unique()
    post = panel[(panel["region"] == TREATED_REGION) & (panel["week"] >= TREATMENT_WEEK)]
    post_churn = post.groupby("customer_id")["churned"].max()

    rdd_df = (customers[customers["customer_id"].isin(at_treatment)]
              [["customer_id", "tenure_months"]].copy())
    rdd_df["churned_post"] = rdd_df["customer_id"].map(post_churn).fillna(0).astype(int)
    rdd_df["above_cutoff"] = (rdd_df["tenure_months"] >= TENURE_CUTOFF).astype(int)
    rdd_df["centered_tenure"] = rdd_df["tenure_months"] - TENURE_CUTOFF
    return rdd_df


def run_rdd(rdd_df, bandwidth=6):
    local = rdd_df[rdd_df["centered_tenure"].abs() <= bandwidth]
    return smf.ols(
        "churned_post ~ above_cutoff + centered_tenure + above_cutoff:centered_tenure",
        data=local
    ).fit(cov_type="HC3"), local


def ltv_comparison(baseline_hazard, theta, old_price_monthly, new_price_monthly, horizon=104):
    """Compute LTV under baseline vs treated hazards over a finite horizon.

    Prices are monthly to match how subscription pricing is communicated;
    converted to weekly revenue to match the weekly hazard timescale.
    """
    weeks = np.arange(horizon)
    old_price_weekly = old_price_monthly * 12 / 52
    new_price_weekly = new_price_monthly * 12 / 52
    baseline_survival = (1 - baseline_hazard) ** weeks
    treated_survival = (1 - (baseline_hazard + theta)) ** weeks
    baseline_ltv = (baseline_survival * old_price_weekly).sum()
    treated_ltv = (treated_survival * new_price_weekly).sum()
    return baseline_ltv, treated_ltv, baseline_survival, treated_survival


def main():
    panel, customers, _, _ = simulate_survival()
    weekly = aggregate_weekly_hazard(panel)
    print(f"Panel rows (at-risk only): {len(panel):,}")

    print("\n--- DiD: regional rollout effect ---")
    did_model = run_did(weekly)
    print(f"Coefficient: {did_model.params['did']:.4f}")

    print("\n--- DiD: effect on exposed customers (tenure >= 12) ---")
    eligible_panel = panel[panel["tenure_months"] >= TENURE_CUTOFF].copy()
    weekly_eligible = aggregate_weekly_hazard(eligible_panel)
    did_eligible = run_did(weekly_eligible)
    print(f"Coefficient: {did_eligible.params['did']:.4f}  (true: 0.0060)")

    print("\n--- Synthetic Control ---")
    weights = fit_synthetic_control(weekly)
    print(weights.round(3))
    gap, _, _ = synthetic_control_gap(weekly, weights)
    print(f"Mean post gap: {gap[TREATMENT_WEEK:].mean():.4f}")

    print("\n--- RDD ---")
    rdd_df = prepare_rdd_data(panel, customers)
    rdd_model, _ = run_rdd(rdd_df)
    print(f"Coefficient: {rdd_model.params['above_cutoff']:.4f}")

    print("\n--- LTV propagation example ---")
    base_ltv, new_ltv, _, _ = ltv_comparison(0.018, 0.005, 15.0, 17.0)
    print(f"Baseline 2yr LTV: ${base_ltv:.2f}")
    print(f"Post-change 2yr LTV: ${new_ltv:.2f}")
    print(f"Net change: ${new_ltv - base_ltv:.2f}")


if __name__ == "__main__":
    main()
