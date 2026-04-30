"""Generate plots for embedding in the article."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import (simulate_survival, aggregate_weekly_hazard, run_did,
                      fit_synthetic_control, synthetic_control_gap,
                      prepare_rdd_data, run_rdd, ltv_comparison,
                      TREATMENT_WEEK, TREATED_REGION, TENURE_CUTOFF, REGIONS, N_WEEKS)

OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 160
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.titleweight"] = "semibold"
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["xtick.labelsize"] = 9
plt.rcParams["ytick.labelsize"] = 9
plt.rcParams["legend.fontsize"] = 9
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["text.parse_math"] = False  # avoid $ interpretation in labels

# Generate panel
panel, customers, _, _ = simulate_survival()
weekly = aggregate_weekly_hazard(panel)


# ---- Plot 1: Weekly hazard by region ----
fig, ax = plt.subplots(figsize=(10, 4.5))
for region in REGIONS:
    sub = weekly[weekly["region"] == region]
    kw = {"linewidth": 2.4, "color": "#1f77b4"} if region == TREATED_REGION \
         else {"alpha": 0.55, "linewidth": 1.4}
    ax.plot(sub["week"], sub["churn_rate"], label=region, **kw)
ax.axvline(TREATMENT_WEEK, color="black", linestyle="--", alpha=0.5, label="Price change")
ax.set_xlabel("Week"); ax.set_ylabel("Weekly churn hazard")
ax.set_title("Weekly hazard by region", loc="left")
ax.legend(loc="upper left", frameon=False, ncol=2)
plt.tight_layout()
plt.savefig(OUT / "01_weekly_hazard.png", bbox_inches="tight")
plt.close()


# ---- Plot 2: DiD West vs pooled comparison ----
pooled = weekly.copy()
pooled["group"] = np.where(pooled["region"] == TREATED_REGION, "West", "Pooled comparison")

# Weighted average across the pooled comparison regions per week
pooled_agg = (pooled.groupby(["group", "week"])
                    .apply(lambda x: pd.Series({
                        "churn_rate": np.average(x["churn_rate"], weights=x["at_risk"]),
                        "at_risk": x["at_risk"].sum(),
                    }), include_groups=False)
                    .reset_index())

fig, ax = plt.subplots(figsize=(10, 4.5))
for group, color, lw in [("West", "#1f77b4", 2.4), ("Pooled comparison", "#d62728", 2.0)]:
    sub = pooled_agg[pooled_agg["group"] == group]
    ax.plot(sub["week"], sub["churn_rate"], label=group, color=color, linewidth=lw)
ax.axvline(TREATMENT_WEEK, color="black", linestyle="--", alpha=0.5, label="Price change")
ax.set_xlabel("Week"); ax.set_ylabel("Weekly churn hazard")
ax.set_title("West vs. pooled comparison group", loc="left")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(OUT / "02_did_pooled.png", bbox_inches="tight")
plt.close()


# ---- Plot 3: DiD event study ----
event_data = weekly.copy()
event_data["event_time"] = event_data["week"] - TREATMENT_WEEK
event_data["treated_region"] = (event_data["region"] == TREATED_REGION).astype(int)
event_model = smf.wls(
    "churn_rate ~ C(event_time) * treated_region + C(region)",
    data=event_data, weights=event_data["at_risk"],
).fit(cov_type="cluster", cov_kwds={"groups": event_data["region"]})

params, bse = event_model.params, event_model.bse
interaction_terms = [p for p in params.index if "C(event_time)" in p and ":treated_region" in p]
rows = []
for term in interaction_terms:
    et = int(term.split("[T.")[1].split("]")[0])
    rows.append({"event_time": et, "coef": params[term], "se": bse[term]})
rows.append({"event_time": 0, "coef": 0.0, "se": 0.0})
event_df = pd.DataFrame(rows).sort_values("event_time").reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.errorbar(event_df["event_time"], event_df["coef"], yerr=1.96 * event_df["se"],
            fmt="o", color="#1f77b4", capsize=3, markersize=4)
ax.axhline(0, color="grey", linewidth=1)
ax.axvline(0, color="black", linestyle="--", alpha=0.5, label="Price change")
ax.set_xlabel("Weeks relative to price change")
ax.set_ylabel("Hazard difference vs. control regions")
ax.set_title("Event study: parallel trends diagnostic", loc="left")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(OUT / "03_event_study.png", bbox_inches="tight")
plt.close()


# ---- Plot 4: Synthetic control actual vs synthetic ----
weights = fit_synthetic_control(weekly)
gap, synthetic, actual = synthetic_control_gap(weekly, weights)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
axes[0].plot(actual.index, actual.values, label="West (actual)", linewidth=2.2, color="#1f77b4")
axes[0].plot(synthetic.index, synthetic.values, label="Synthetic West",
             linewidth=2.2, linestyle="--", color="#d62728")
axes[0].axvline(TREATMENT_WEEK, color="black", linestyle="--", alpha=0.5)
axes[0].set_xlabel("Week"); axes[0].set_ylabel("Weekly hazard")
axes[0].set_title("Treated vs. synthetic counterfactual", loc="left")
axes[0].legend(frameon=False)

axes[1].plot(gap.index, gap.values, color="#2ca02c", linewidth=2)
axes[1].axvline(TREATMENT_WEEK, color="black", linestyle="--", alpha=0.5)
axes[1].axhline(0, color="grey", linewidth=1)
axes[1].set_xlabel("Week"); axes[1].set_ylabel("Gap (actual - synthetic)")
axes[1].set_title("Gap chart", loc="left")
plt.tight_layout()
plt.savefig(OUT / "04_synthetic_control.png", bbox_inches="tight")
plt.close()


# ---- Plot 5: RDD ----
rdd_df = prepare_rdd_data(panel, customers)
BANDWIDTH = 6
rdd_model, _ = run_rdd(rdd_df, bandwidth=BANDWIDTH)

# Bin by integer-month tenure for the scatter (continuous tenure means binning helps)
rdd_df["tenure_bin"] = np.floor(rdd_df["tenure_months"]).astype(int)
binned = (rdd_df.groupby("tenure_bin", as_index=False)
                .agg(churn_rate=("churned_post", "mean"),
                     n=("churned_post", "size")))
binned = binned[binned["n"] >= 30]  # drop sparse bins

fig, ax = plt.subplots(figsize=(10, 4.8))
ax.scatter(binned["tenure_bin"], binned["churn_rate"], s=binned["n"] / 6,
           alpha=0.7, color="#1f77b4", edgecolor="white")

left_x = np.linspace(TENURE_CUTOFF - BANDWIDTH, TENURE_CUTOFF, 50)
right_x = np.linspace(TENURE_CUTOFF, TENURE_CUTOFF + BANDWIDTH, 50)
p = rdd_model.params
left_y = p["Intercept"] + p["centered_tenure"] * (left_x - TENURE_CUTOFF)
right_y = (p["Intercept"] + p["above_cutoff"]
           + (p["centered_tenure"] + p["above_cutoff:centered_tenure"]) * (right_x - TENURE_CUTOFF))

ax.plot(left_x, left_y, color="#d62728", linewidth=2.5, label="Below cutoff fit")
ax.plot(right_x, right_y, color="#2ca02c", linewidth=2.5, label="Above cutoff fit")
ax.axvline(TENURE_CUTOFF, color="black", linestyle="--", alpha=0.5, label=f"Cutoff = {TENURE_CUTOFF}")
ax.set_xlabel("Tenure at price change (months)")
ax.set_ylabel("Cumulative post-period churn rate")
ax.set_title("Regression discontinuity at the tenure cutoff", loc="left")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(OUT / "05_rdd.png", bbox_inches="tight")
plt.close()


# ---- Plot 6: LTV breakeven ----
def ltv_one(weekly_hazard, monthly_price, horizon=104):
    weeks = np.arange(horizon)
    weekly_price = monthly_price * 12 / 52
    survival = (1 - weekly_hazard) ** weeks
    return (survival * weekly_price).sum()

baseline_h = 0.018
theta = 0.005
old_price = 15.0
new_price = 17.0

baseline_ltv = ltv_one(baseline_h, old_price)
treated_ltv  = ltv_one(baseline_h + theta, new_price)

price_grid = np.linspace(15.0, 22.0, 100)
ltv_grid = np.array([ltv_one(baseline_h + theta, p) for p in price_grid])
breakeven_price = price_grid[np.searchsorted(ltv_grid, baseline_ltv)]

fig, ax = plt.subplots(figsize=(10, 4.8))
ax.plot(price_grid, ltv_grid, color="#1f77b4", linewidth=2.5,
        label=f"Post-change LTV at theta = {theta}")
ax.axhline(baseline_ltv, color="grey", linestyle="--",
           label=f"Baseline LTV  ${baseline_ltv:.0f}")
ax.axvline(breakeven_price, color="red", linestyle="--",
           label=f"Breakeven price  ${breakeven_price:.2f}/mo")
ax.scatter([new_price], [treated_ltv], s=80, color="#d62728", zorder=5,
           label=f"Proposed (${new_price:.0f}/mo) -> LTV ${treated_ltv:.0f}")
ax.set_xlabel("Monthly price ($)"); ax.set_ylabel("2-year LTV per exposed customer ($)")
ax.set_title("Breakeven analysis", loc="left")
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.savefig(OUT / "06_breakeven.png", bbox_inches="tight")
plt.close()

# ---- Plot 6: ITS illustration on West alone ----
west_panel = panel[panel["region"] == TREATED_REGION]
west_weekly = (west_panel.groupby("week", as_index=False)
                          .agg(churn_rate=("churned", "mean"),
                               at_risk=("customer_id", "count")))
west_weekly["time"] = west_weekly["week"]
west_weekly["post"] = (west_weekly["week"] >= TREATMENT_WEEK).astype(int)
west_weekly["time_since"] = (west_weekly["week"] - TREATMENT_WEEK).clip(lower=0)

its_west = smf.wls(
    "churn_rate ~ time + post + time_since",
    data=west_weekly, weights=west_weekly["at_risk"],
).fit(cov_type="HAC", cov_kwds={"maxlags": 4})

p = its_west.params
weeks_grid = np.arange(N_WEEKS)
# Pre-period fitted trend extrapolated forward as the counterfactual
counterfactual = p["Intercept"] + p["time"] * weeks_grid
# Post-period actual fit (with level shift and slope change)
post_mask = weeks_grid >= TREATMENT_WEEK
fitted = (p["Intercept"] + p["time"] * weeks_grid
          + p["post"] * post_mask.astype(int)
          + p["time_since"] * (weeks_grid - TREATMENT_WEEK).clip(min=0))

fig, ax = plt.subplots(figsize=(10, 4.8))
ax.plot(west_weekly["week"], west_weekly["churn_rate"],
        color="#1f77b4", linewidth=2.0, label="West (actual)", alpha=0.85)
ax.plot(weeks_grid[:TREATMENT_WEEK + 1], counterfactual[:TREATMENT_WEEK + 1],
        color="#2ca02c", linewidth=2.5, label="Pre-period trend fit")
ax.plot(weeks_grid[TREATMENT_WEEK:], counterfactual[TREATMENT_WEEK:],
        color="#2ca02c", linewidth=2.0, linestyle="--",
        label="Counterfactual extrapolation")
ax.axvline(TREATMENT_WEEK, color="black", linestyle="--", alpha=0.5, label="Price change")
ax.axvspan(TREATMENT_WEEK, N_WEEKS - 1, color="grey", alpha=0.08)
ax.set_xlabel("Week"); ax.set_ylabel("Weekly churn hazard")
ax.set_title("ITS illustration: West treated as a single globally treated unit", loc="left")
ax.legend(frameon=False, loc="upper left")
plt.tight_layout()
plt.savefig(OUT / "07_its.png", bbox_inches="tight")
plt.close()

for p in sorted(OUT.glob("*.png")):
    print(f"  {p.name}: {p.stat().st_size:,} bytes")
