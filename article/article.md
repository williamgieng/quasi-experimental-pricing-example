# Measuring Price Changes When A/B Testing Isn't an Option

### A practitioner's guide to causal measurement in subscription pricing.

---

Pricing changes are among the highest-leverage decisions a subscription business makes. They also tend to be the hardest to measure with the tools most analytics teams reach for first. The reason is structural: in most cases, you cannot run a clean customer-level A/B test on price.

Legal will object to charging different customers different amounts for the same product. Billing systems were built around one price ladder per market. Finance does not want a randomized fraction of the base sitting on a price the rest of the customers are not eligible for. And even when none of those are blockers, pricing usually rolls out at the market or segment level rather than the customer level, which kills your unit of randomization before you start.

So you end up where most pricing analytics teams live. The change has been decided. It is going to ship to a defined population on a defined date. Your job is to estimate what it actually did to revenue, churn, and lifetime value. The standard A/B toolkit is the wrong instrument here. Quasi-experimental design is the right one. The harder part is not fitting the model. It's being clear about which causal question you're answering before you reach for one.

## Define the question before the method

The same price change can produce three legitimately different "effects":

- **Regional rollout effect.** What was the average effect on the entire region where the new price applied? Finance usually wants this number because it lines up with how revenue is reported.
- **Effect on exposed customers.** What was the effect on the customers who actually paid the new price? Product wants this number because it speaks to whether the policy worked.
- **Local effect at the cutoff.** What was the effect on customers right at the eligibility boundary? Strategy wants this number because it speaks to where the rule should sit next time.

These are different estimands, and they are not interchangeable. The regional estimate is diluted by grandfathered customers. The exposed estimate isolates the policy effect. The cutoff estimate is the cleanest causally, but it only generalizes to customers near the boundary.

The methods that follow are different ways of constructing a counterfactual. Difference-in-differences and synthetic control can both answer the regional rollout question, but they make different assumptions about what the treated region would have looked like in the absence of the change. Regression discontinuity answers a narrower question more cleanly: the local effect for customers near the eligibility cutoff.

The code below runs on a synthetic subscription dataset where churn is *absorbing* (once a customer leaves they leave; they no longer contribute to the at-risk pool), the analytical unit is the *weekly hazard* (churn events divided by customers at risk that week), and *baseline hazard varies smoothly with tenure*. Many causal-inference tutorials use repeated binary churn flags that can fire week after week. That is wrong for retention analytics, and it inflates statistical power in ways that look impressive and are not.

## The setup

Twenty thousand customers, five regions, fifty-two weeks. A price change rolls out to the West region at week 26. Within West, only customers with at least 12 months of tenure are exposed; everyone below the cutoff is grandfathered onto the old price. The true effect baked into the simulation is a 0.6 percentage point lift in weekly churn hazard for exposed customers. That number is a parameter we set, chosen to sit in a plausible range for a price-induced churn lift in subscription businesses; baking in a known truth lets us check how well each method recovers it.

This is intentionally a teaching setup. Five regions is on the small side for synthetic control, twenty-six weeks of pre-period is on the short side for trend diagnostics, and one treatment shock is cleaner than what most rollouts actually look like. The point is to make the methods inspectable, not to pretend the data shape matches production.

```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize

RNG = np.random.default_rng(42)
N_CUSTOMERS, N_WEEKS = 20_000, 52
TREATMENT_WEEK, TENURE_CUTOFF = 26, 12
TRUE_EFFECT = 0.006
TREATED_REGION = "West"
REGIONS = ["West", "Central", "Northeast", "Southeast", "Mountain"]
REGION_BASELINE = {"West": 0.018, "Central": 0.020, "Northeast": 0.017,
                   "Southeast": 0.022, "Mountain": 0.019}

customers = pd.DataFrame({
    "customer_id": np.arange(N_CUSTOMERS),
    "region": RNG.choice(REGIONS, size=N_CUSTOMERS),
    "tenure_months": RNG.uniform(1, 48, size=N_CUSTOMERS),
})

regions_arr = customers["region"].values
tenures_arr = customers["tenure_months"].values
base_hazards = np.array([REGION_BASELINE[r] for r in regions_arr])
# Senior customers churn less; the gradient gives RDD a smooth running variable
tenure_effect = -0.006 * np.log1p(tenures_arr) / np.log1p(48)
weeks_arr = np.arange(N_WEEKS)
season = 0.002 * np.sin(2 * np.pi * weeks_arr / 52)

is_eligible = (regions_arr == TREATED_REGION) & (tenures_arr >= TENURE_CUTOFF)
exposed_matrix = np.zeros((N_CUSTOMERS, N_WEEKS), dtype=bool)
exposed_matrix[is_eligible, TREATMENT_WEEK:] = True

hazard_matrix = (base_hazards[:, None] + tenure_effect[:, None] + season[None, :]
                 + TRUE_EFFECT * exposed_matrix.astype(float))
hazard_matrix = np.clip(hazard_matrix, 0.001, 0.20)

# Absorbing churn: take each customer's first failure week
draws = RNG.uniform(size=(N_CUSTOMERS, N_WEEKS))
would_churn = draws < hazard_matrix
has_churn = would_churn.any(axis=1)
first_churn = np.where(has_churn, np.argmax(would_churn, axis=1), N_WEEKS)
at_risk = first_churn[:, None] >= weeks_arr[None, :]
actual_churn = np.zeros((N_CUSTOMERS, N_WEEKS), dtype=bool)
actual_churn[has_churn, first_churn[has_churn]] = True

panel = pd.DataFrame({
    "customer_id":   np.repeat(customers["customer_id"].values, N_WEEKS),
    "region":        np.repeat(customers["region"].values, N_WEEKS),
    "tenure_months": np.repeat(customers["tenure_months"].values, N_WEEKS),
    "week":          np.tile(weeks_arr, N_CUSTOMERS),
    "exposed":       exposed_matrix.ravel(),
    "at_risk":       at_risk.ravel(),
    "churned":       actual_churn.ravel().astype(int),
})
panel = panel[panel["at_risk"]].drop(columns=["at_risk"]).reset_index(drop=True)
```

After flattening to a long panel and restricting to at-risk customer-weeks, the weekly hazard by region falls out of a single groupby:

```python
weekly = (panel.groupby(["region", "week"], as_index=False)
              .agg(churn_rate=("churned", "mean"),
                   at_risk=("customer_id", "count")))
```

![Weekly churn hazard by region. The West (treated) region tracks closely with comparison regions before the price change at week 26, then sits visibly above the pack afterward.](images/01_weekly_hazard.png)

## Method 1: Difference-in-Differences

**Business question:** What was the average effect of the price change on the treated region's churn?

**Method-specific estimand:** Average treatment effect on the treated region, relative to the untreated comparison set under a parallel-trends assumption.

**Identifying assumption:** Parallel trends. In the absence of the price change, West's hazard would have moved in parallel to the untreated comparison set chosen *before* looking at the post-period.

```python
did_data = weekly.copy()
did_data["post"] = (did_data["week"] >= TREATMENT_WEEK).astype(int)
did_data["treated_region"] = (did_data["region"] == TREATED_REGION).astype(int)
did_data["did"] = did_data["post"] * did_data["treated_region"]

did_model = smf.wls(
    "churn_rate ~ post + treated_region + did",
    data=did_data, weights=did_data["at_risk"],
).fit(cov_type="cluster", cov_kwds={"groups": did_data["region"]})

# Regional DiD coefficient: 0.0042  (95% CI: [0.0037, 0.0048])
```

I use weighted least squares because the outcome is an aggregated region-week churn rate; weighting by customers at risk gives more influence to rates from larger risk pools and less to noisier estimates from smaller ones.

It helps to see what DiD is comparing before trusting the coefficient. The regression collapses the four non-West regions into a single weighted comparison series; the chart below shows that pooled comparison alongside West directly.

![West vs. the pooled comparison group built from the four non-West regions, weighted by at-risk count. The pooled comparison is not a perfect visual match for West, but the two series sit in a similar hazard range without sustained divergence before the price change. The event-study plot below is the more formal parallel-trends check.](images/02_did_pooled.png)

Comparison group selection is doing real work that the regression specification hides. In this synthetic example, the non-West regions are usable comparisons because they were generated from the same underlying business and differ only modestly in baseline churn. In production I would not just throw every untreated region into the model. I would use *only pre-treatment information* to inspect hazard levels, slopes, seasonality, customer mix, and known business shocks, then exclude any region that is clearly not a credible counterfactual for the treated unit. I would also rerun the analysis across two or three defensible comparison sets to check that the estimate is not being driven by one convenient donor choice.

Cluster-robust standard errors at the region level matter, because that is the level at which treatment varies. Naive standard errors will be much too small and will deliver "significant" results that are not.

The CI shown above is illustrative. With only five regional clusters, cluster-robust standard errors are known to be downward-biased. For an actual rollout with few clusters, randomization inference or a wild cluster bootstrap is the right tool before any interval gets surfaced to leadership.

The estimate above is the regional rollout effect. Restricting the panel to customers above the eligibility cutoff before running the same DiD answers the Product question instead:

```python
eligible = panel[panel["tenure_months"] >= TENURE_CUTOFF].copy()
# ...same DiD, run on eligible only
# Effect on exposed:        0.0052
# Regional rollout effect:  0.0042
```

These are different numbers because they answer different questions. The exposed-only estimate is roughly the true causal effect on customers who actually faced the new price. The regional estimate is diluted by the grandfathered share. The regional number is the better input for rollout-level forecasting because it reflects the policy as implemented; the exposed-only number is the better input for understanding the customer impact among those who actually paid the new price.

**Diagnostic.** The event-study extension traces the dynamic effect and gives you a visual check on parallel trends. Pre-period interaction coefficients should hover around zero; post-period coefficients should jump after the treatment week. If the pre-period coefficients trend, parallel trends is suspect and DiD is biased.

![Event-study coefficients with 95% confidence bands. Pre-period coefficients sit around zero, supporting parallel trends; post-period coefficients elevate after the price change.](images/03_event_study.png)

**Failure mode that bites people: anticipation.** Pricing changes leak. If customers in the treated region heard about the price hike before the official date, some of them will churn early, contaminating the pre-period. The event-study plot will surface this as a slope or jump in the pre-period coefficients, which is part of why I always look at the plot rather than the single coefficient.

**Reading the result.** A churn hazard increase of about 0.4 percentage points per week, attributable to the price change, on a base hazard around 1.8%. The exposed-only estimate is somewhat larger because the regional number is diluted by grandfathered customers who never saw the new price. Whether this is net positive depends on revenue uplift compared against the LTV impact of accelerated churn. We will get to that.

## Method 2: Synthetic Control

**Business question:** What was the effect of the price change on West's churn, against a counterfactual built from a weighted blend of untreated regions?

**Method-specific estimand:** Effect on the West region relative to a synthetic counterfactual built from a weighted combination of untreated donor regions.

**Identifying assumption:** A weighted average of the donor pool can credibly approximate the counterfactual trajectory. Practically, the synthetic control should track the treated region closely throughout the pre-period.

```python
pre = weekly[weekly["week"] < TREATMENT_WEEK]
pre_wide = pre.pivot(index="week", columns="region", values="churn_rate")
target = pre_wide[TREATED_REGION].values
donors = pre_wide.drop(columns=[TREATED_REGION])

def fit_sc(target, donor_matrix):
    n = donor_matrix.shape[1]
    res = minimize(
        lambda w: np.sum((target - donor_matrix @ w) ** 2),
        np.ones(n) / n, bounds=[(0, 1)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
    )
    return res.x

weights = pd.Series(fit_sc(target, donors.values), index=donors.columns)
```

Non-negative weights summing to one mean the synthetic control can only sit "inside" the donor pool, never outside it. That prevents the model from extrapolating beyond the regions you actually have data for. With weights in hand, the gap between West and its synthetic counterfactual is what gets reported:

```python
full_wide = weekly.pivot(index="week", columns="region", values="churn_rate")
synthetic = full_wide.drop(columns=[TREATED_REGION]) @ weights
gap = full_wide[TREATED_REGION] - synthetic

print(f"Mean post-treatment gap: {gap[TREATMENT_WEEK:].mean():.4f}")
# Mean post-treatment gap: 0.0033
```

![Left: actual West hazard against the synthetic counterfactual built from donor regions. Right: the gap between actual and synthetic, with the post-treatment portion as the estimated effect.](images/04_synthetic_control.png)

**Diagnostic: placebo tests.** Re-run the procedure pretending each donor was the treated unit. If the real treatment effect sits in the tail of the placebo distribution, you have something. If half the placebos look like the treatment effect, you have noise.

**Failure mode: short pre-periods.** With only a handful of pre-treatment observations, the fit can look great in-sample and generalize poorly. I would not trust synthetic control with fewer than two or three pre-treatment seasons of data when seasonality is a real component of churn.

**Reading the result.** The synthetic control estimate points in the same direction as DiD. I would not overclaim it from this teaching setup, though. With four donor regions and 26 pre-treatment weeks, the pre-period fit is directionally useful rather than tight, and the gap chart shows that. In a real pricing analysis I would want more donors, a longer pre-period, and full placebo testing before treating synthetic control as the primary estimate. Here it serves as triangulation: a weighted counterfactual showing a post-treatment gap in the same direction as DiD strengthens the pricing-response story without replacing the diagnostic work.

## Method 3: Regression Discontinuity Design

**Business question:** What is the effect of being on the new price for a customer right at the eligibility cutoff?

**Method-specific estimand:** Local average treatment effect at the tenure cutoff.

**Identifying assumption:** Continuity. In the absence of the eligibility rule, expected outcomes would be a smooth function of tenure across the cutoff.

RDD is one of the most underused methods in pricing analytics, and often the most credible when it applies. It needs a sharp threshold on a continuous running variable that determines treatment. Tenure-based pricing rules, credit-score-based offers, usage-tier upgrades, grandfathering rules: all of them create exactly these discontinuities in the wild. Local to the cutoff, treatment is essentially as good as random. A customer at 11.5 months versus 12.5 months is nearly identical on everything except which side of the rule they land on.

```python
# Restrict to West customers still at risk at the treatment week
at_treatment = panel[(panel["region"] == TREATED_REGION)
                     & (panel["week"] == TREATMENT_WEEK)]["customer_id"].unique()
post = panel[(panel["region"] == TREATED_REGION) & (panel["week"] >= TREATMENT_WEEK)]
post_churn = post.groupby("customer_id")["churned"].max()

rdd_df = (customers[customers["customer_id"].isin(at_treatment)]
          [["customer_id", "tenure_months"]].copy())
rdd_df["churned_post"] = rdd_df["customer_id"].map(post_churn).fillna(0).astype(int)
rdd_df["above_cutoff"] = (rdd_df["tenure_months"] >= TENURE_CUTOFF).astype(int)
rdd_df["centered_tenure"] = rdd_df["tenure_months"] - TENURE_CUTOFF

local = rdd_df[rdd_df["centered_tenure"].abs() <= 6]
rdd_model = smf.ols(
    "churned_post ~ above_cutoff + centered_tenure + above_cutoff:centered_tenure",
    data=local,
).fit(cov_type="HC3")
```

The `above_cutoff` coefficient is the local average treatment effect: the jump in cumulative post-period churn at the eligibility boundary.

![Cumulative post-period churn rate against tenure at the price change. The smooth downward trend reflects the natural tenure gradient; the jump at the cutoff is the local treatment effect.](images/05_rdd.png)

**Diagnostics.** Two checks. First, the running variable should not be manipulable around the cutoff. A histogram of tenure should be smooth across it, with no pile-up of customers just above or below the threshold; the McCrary density test is the formal version of that check. Second, run the same regression on covariates that should not jump at the cutoff (signup channel, prior product mix). If those jump, your discontinuity is not clean.

**Failure mode.** The effect is local. RDD does not tell you what happens at 36 months of tenure. That is a feature when you want a clean answer, and a constraint when leadership wants to generalize.

**Reading the result.** Right at the cutoff, customers exposed to the new price churned at a meaningfully higher rate over the post-period than otherwise-identical customers who were grandfathered in. Because the comparison is at the boundary, this is the cleanest causal estimate available for the policy itself. The caveat is that the answer applies near the cutoff. Generalizing to customers far above or below requires additional assumptions. If the question is whether to move the cutoff, RDD is the right answer. If the question is whether to extend the price change to all tenures, RDD plus a heterogeneity model is what you need.

## Choosing between the methods

The right method depends on which counterfactual the data can credibly support, and how specific the business question needs to be.

| Method | Estimand | Assumption | When it shines | When it fails |
|---|---|---|---|---|
| DiD | ATT on treated region or exposed subset | Parallel trends | Multiple groups, treatment varies at group level | Anticipation, divergent pre-trends |
| Synthetic Control | Counterfactual for one treated unit | Donor weights generalize to post-period | Long pre-period, usable donor pool | Short pre-period; shocks to the donor pool |
| RDD | Local effect at sharp cutoff | Continuity at the cutoff | Sharp eligibility rule | Manipulation; effect of interest is far from the cutoff |

In production I run more than one and look for triangulation. DiD, synthetic control, and RDD do not estimate the same quantity. DiD captures the regional rollout effect, synthetic control builds an alternative counterfactual for the same region, and RDD isolates the local effect right at the cutoff. When those three different estimates all tell a consistent story, I am more confident the business is seeing a real pricing response rather than a modeling artifact. When they disagree sharply, the disagreement itself is information about which assumption is breaking.

## Translating the effect into revenue and LTV

A churn coefficient is not a pricing decision. The same hazard increase can be net positive or net negative for the business depending on the price uplift and the customer mix. The estimate has to be propagated to LTV before the change can be called a win or a loss.

Suppose we recovered θ̂ = 0.005 weekly hazard lift among exposed customers. The old monthly price was \$15 and the new monthly price is \$17 (a 13% increase). To keep hazard and revenue on the same timescale, we convert the monthly price to weekly revenue:

```python
def ltv(weekly_hazard, monthly_price, horizon=104):
    weeks = np.arange(horizon)
    weekly_price = monthly_price * 12 / 52
    survival = (1 - weekly_hazard) ** weeks
    return (survival * weekly_price).sum()

baseline_h, theta = 0.018, 0.005
old_price, new_price = 15.0, 17.0   # monthly

baseline_ltv = ltv(baseline_h, old_price)              # $163.23
treated_ltv  = ltv(baseline_h + theta, new_price)      # $155.40
# Net LTV change per exposed customer: -$7.83
```

The 13% price increase actually *reduces* per-customer 2-year LTV in this example. Accelerated churn shrinks the lifetime over which the new price gets collected, and the math runs the wrong way. This is the kind of finding that turns "the price change worked, churn went up but revenue went up too" into "the price change shipped a 5% LTV hit, even though Q1 revenue looked fine."

A more useful question: how much price increase would the business need to charge to break even on the LTV impact?

```python
price_grid = np.linspace(15.0, 22.0, 100)   # monthly prices
ltv_grid = np.array([ltv(baseline_h + theta, p) for p in price_grid])
breakeven_price = price_grid[np.searchsorted(ltv_grid, baseline_ltv)]
# Breakeven monthly price: $17.90
```

![Breakeven analysis. The proposed $17 price sits below the baseline LTV line; the price would need to be roughly $17.90 to recover the LTV lost to elevated churn.](images/06_breakeven.png)

Important caveat: this breakeven calculation holds the estimated churn response fixed. In reality, raising the price further would likely raise the churn response too. The breakeven point is a directional planning input, not a recommendation to push the price higher.

**Reading the result.** The price change generated a churn hazard lift of roughly half a percentage point per week among exposed customers, and at the proposed \$17 monthly price the implied 2-year LTV is below baseline. To offset the churn impact at the same θ̂, the price would have to be closer to \$18 per month. Two paths from there: revisit the price level under a more complete elasticity model rather than assuming the same churn response holds at any price, or apply the increase only to segments where the churn response is smaller (longer tenure, lower price sensitivity, stickier engagement). I would not roll the change to additional regions until we know which segment drove the elevated churn.

The decomposition is the deliverable. The causal estimate is just the input.

## Real-world extension: when there is no control group

The three methods above all assume some form of comparison: a donor region, a counterfactual built from peers, customers below an eligibility cutoff. But pricing rollouts are often global. A streaming service raises prices for everyone on the same day, with no holdout, no donors, and no eligibility threshold. None of the methods above identifies the effect cleanly.

The fallback is **interrupted time series** (ITS). The counterfactual gets built entirely from the pre-period trajectory of the treated unit, and you estimate the level shift and slope change at the intervention date.

```python
# ITS sketch: df is the aggregate weekly hazard series for the globally treated business
df = (panel.groupby("week", as_index=False)
           .agg(churns=("churned", "sum"),
                at_risk=("customer_id", "count")))
df["churn_rate"] = df["churns"] / df["at_risk"]

df["time"] = df["week"]
df["post"] = (df["week"] >= TREATMENT_WEEK).astype(int)
df["time_since"] = (df["week"] - TREATMENT_WEEK).clip(lower=0)

its_model = smf.wls(
    "churn_rate ~ time + post + time_since",
    data=df, weights=df["at_risk"],
).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
# post coefficient:        immediate level shift at the intervention
# time_since coefficient:  change in slope after the intervention
```

The identifying assumption is stronger than DiD's parallel trends. Instead of comparing two groups, you are extrapolating one group's pre-trend into the post-period and calling the residual a treatment effect. Anything else that happened around the intervention date (a competitor launch, a marketing campaign, an unmodeled seasonal shift) shows up as part of your estimated effect.

To make ITS concrete, the chart below treats West as if it were the full business and no donor regions were available. The dashed line is the pre-period trend projected forward, which serves as the counterfactual in the absence of a control group.

![ITS illustration treating West as a single globally treated unit. The solid green line is the pre-period linear trend; the dashed extension is its projection into the post-period, which serves as the counterfactual. The blue line is the actual weekly hazard, which sits visibly above the counterfactual after week 26.](images/07_its.png)

The visual intuition is simple: ITS asks whether the observed series breaks away from its own pre-period trajectory after the intervention. That can be useful, but it is weaker than designs with a real comparison group, because any concurrent shock can masquerade as a treatment effect.

For richer setups, Bayesian structural time series extends ITS by modeling seasonality and other latent components explicitly, with credible intervals that respect serial correlation. Google's `CausalImpact` package is the canonical implementation.

**Reading the result.** ITS is the method of last resort, not the method of first choice. When a global rollout is being planned, I push for some form of phased rollout, geographic stagger, or holdout cohort, even at small scale, before the change ships. Even a small holdout for a limited window can move the analysis from ITS toward a more credible DiD-style design, and the credibility difference is large. When ITS really is the only option, I report the level shift and slope change separately, run the model on placebo intervention dates in the pre-period to test for spurious findings, and explicitly list the concurrent events I cannot rule out as confounders.

## Real-world extension: treatment intensity is rarely uniform

Pricing changes in production are rarely a single number applied to the entire treated population. Different packages get different increases because prior experiments or analyst priors suggest different elasticities. Premium might absorb a \$4 lift; Basic might get \$1.

Once treatment intensity varies, binary DiD is no longer enough. The natural extension uses the percentage price increase as a continuous treatment, with package fixed effects to absorb level differences:

```python
# Treatment intensity DiD (sketch)
# Assumes panel already carries old_price, new_price, post, and package columns,
# with weekly_with_intensity derived from them.
panel["pct_increase"] = (panel["new_price"] / panel["old_price"] - 1) * panel["post"]

did_intensity = smf.wls(
    "churn_rate ~ pct_increase + C(package) + C(week) + C(region)",
    data=weekly_with_intensity, weights=weekly_with_intensity["at_risk"],
).fit(cov_type="cluster", cov_kwds={"groups": weekly_with_intensity["region"]})
```

The temptation is to read the coefficient on `pct_increase` as a marginal effect: "for every 1 point of price uplift, hazard rises by X." That interpretation is rarely defensible, because package assignment to a price tier is almost never random. Premium probably got a larger increase precisely because Premium customers had historically lower churn elasticity. Basic probably got a smaller increase because the team already knew Basic customers were price-sensitive. The size of the increase is correlated with characteristics that drive churn on their own.

This changes the estimand. What you can usually defend is the effect of the pricing policy as implemented. What you usually cannot defend, without instruments or design discontinuities, is the marginal effect of a larger increase. Distinguishing those two in the executive readout is the difference between a clean answer and a misleading one.

In practice I report the policy effect, run package-by-package estimates as a robustness check, and flag the marginal interpretation as something to investigate with a designed experiment, not assume from the rollout data.

## A few closing pitfalls

A short list of things that quietly invalidate quasi-experimental analyses in subscription businesses:

1. **Spillovers.** Treated and comparison customers see each other's prices on social media, in shared households, or via competitive shopping. SUTVA violations are not theoretical here.
2. **Anticipation.** Pricing changes leak. If customers reacted before the official date, your pre-period is dirty.
3. **Weak pre-periods.** Synthetic control with three weeks of history is fancy fiction. Be honest about how much pre-period data the method actually needs.
4. **Few clusters.** Five regions sound like a lot until you remember DiD inference is happening at the cluster level. Wild cluster bootstrap is the standard fix.
5. **Estimand drift.** The number you quote in the executive summary should answer the question the executive asked. Confusing the regional rollout effect with the effect on exposed customers, or with the local effect at the cutoff, is the most common mistake I see in pricing reads.

The methods are tools. The judgment is the work.

---

*All code in this article runs end to end on the synthetic dataset. The full notebook with plots, placebo tests, and diagnostic checks is on [GitHub](https://github.com/<your-user>/quasi-experimental-pricing) and runnable directly in [Colab](https://colab.research.google.com/github/<your-user>/quasi-experimental-pricing/blob/main/notebook/quasi_experimental_pricing.ipynb).*
