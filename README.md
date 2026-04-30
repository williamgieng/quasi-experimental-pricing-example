# Measuring Price Changes When A/B Testing Isn't an Option

Companion repository for the article *Measuring Price Changes When A/B Testing Isn't an Option: A Practitioner's Guide to Causal Measurement in Subscription Pricing*.

This repo implements four causal inference methods on a synthetic subscription pricing dataset, plus a worked LTV propagation:

1. **Difference-in-Differences (DiD)**, run both on regional aggregates (regional rollout effect) and on the eligible subpopulation (effect on exposed), with an event-study extension and cluster-robust standard errors
2. **Synthetic Control** via constrained optimization, with placebo-based inference
3. **Regression Discontinuity Design (RDD)** at the eligibility cutoff, with manipulation and continuity checks
4. **Interrupted Time Series (ITS)** for the no-control-group case, illustrated on the treated unit alone

The analysis then translates the estimated churn effect into 2-year LTV and a breakeven price calculation, because a hazard coefficient is the start of the analysis, not the end.

## Structure

```
.
├── notebook/
│   └── quasi_experimental_pricing.ipynb   # Full analysis with embedded plots
├── src/
│   └── analysis.py                        # Script version, runs end to end
├── article/
│   └── article.md                         # The article in Markdown
├── images/
│   └── *.png                              # Plots used in the article
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick start

```bash
git clone https://github.com/<your-user>/quasi-experimental-pricing.git
cd quasi-experimental-pricing
pip install -r requirements.txt

# Run the full analysis as a script
python src/analysis.py

# Or open the notebook
jupyter notebook notebook/quasi_experimental_pricing.ipynb
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-user>/quasi-experimental-pricing/blob/main/notebook/quasi_experimental_pricing.ipynb)

## What's in the notebook

The notebook is fully executed with all plots embedded, so it renders directly on GitHub. It walks through:

- A synthetic 20,000-customer panel with absorbing churn, weekly hazards on at-risk denominators, regional baselines, mild seasonality, a smooth tenure gradient on baseline churn, and a known true treatment effect (0.6 pp on weekly hazard for eligible-treated customers)
- Defining the estimand before reaching for a method (regional rollout vs. effect on exposed vs. local effect at the cutoff)
- DiD on regional aggregates and on the eligible subpopulation, with cluster-robust SEs and a few-clusters caveat
- An event-study plot to inspect parallel trends and dynamic effects
- Synthetic control with weights constrained to be non-negative and sum to one
- A sharp RDD on the tenure cutoff with manipulation and continuity checks
- ITS as a fallback when no control group exists
- Translating the estimated hazard lift into a 2-year LTV change and a breakeven monthly price

## Method recovery on the synthetic data

True effect: +0.006 on weekly hazard, applied only to eligible-treated customers (West region, tenure ≥ 12 at week 26).

| Method | Estimand | Estimate |
|--------|----------|----------|
| DiD on regional aggregates | Regional rollout effect | 0.0042 |
| DiD on eligible subpopulation | Effect on exposed | 0.0052 |
| Synthetic Control | Counterfactual gap | 0.0033 (mean post-treatment) |
| RDD at the cutoff | Local effect (cumulative post-period churn) | 0.1016 |

The estimates differ because they answer different causal questions, not because the methods disagree. See the article for the full discussion.

## License

MIT. See `LICENSE`.
