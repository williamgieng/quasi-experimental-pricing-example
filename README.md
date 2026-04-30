# Measuring Price Changes When A/B Testing Isn't an Option

Companion repository for the Towards Data Science article *Measuring Price Changes When A/B Testing Isn't an Option: A Practitioner's Guide to Quasi-Experimental Design*.

This repo implements three causal inference methods on a synthetic subscription pricing dataset:

1. **Difference-in-Differences (DiD)**, run both on regional aggregates (regional ITT) and on the eligible subpopulation (ATT on exposed), with an event-study extension and cluster-robust standard errors
2. **Synthetic Control** with placebo-based inference
3. **Regression Discontinuity Design (RDD)** at the eligibility cutoff, with manipulation and continuity checks

Then it translates the estimated churn effect into revenue and LTV implications, because a hazard coefficient is the start of the analysis, not the end.

## Structure

```
.
├── notebook/
│   └── quasi_experimental_pricing.ipynb   # Full analysis with embedded plots
├── src/
│   └── analysis.py                        # Script version, runs end to end
├── article/
│   └── article.md                         # The TDS article in Markdown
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

- A synthetic 50,000-customer panel with absorbing churn, time-varying hazards, regional baselines, mild seasonality, and a known true treatment effect (0.6 pp on weekly hazard for eligible-treated customers)
- Defining the estimand before reaching for a method (regional ITT vs. ATT on exposed vs. local effect at cutoff)
- DiD on regional aggregates and on the eligible subpopulation, with cluster-robust SEs
- An event-study plot to inspect parallel trends and dynamic effects
- Synthetic control via constrained optimization, with placebo-based inference
- A sharp RDD on the tenure cutoff with manipulation and density checks
- Translating the estimated hazard lift into expected weeks lost, breakeven ARPU lift, and 2-year LTV change

After each method there is a short *What I would tell the business* paragraph, framing the result for Finance, Product, and Growth stakeholders.

## Method recovery on the synthetic data

True effect: +0.006 on weekly hazard, applied only to eligible-treated customers (West region, tenure ≥ 12 at week 26).

| Method | Estimand | Estimate |
|--------|----------|----------|
| DiD on regional aggregates | Regional ITT | ~0.005 pp |
| DiD on eligible subpopulation | ATT on exposed | ~0.007 pp |
| Synthetic Control | Regional ITT | ~0.004 pp |
| RDD at the cutoff | Local effect, 26-wk cumulative | ~0.10 pp |

The estimates differ because they answer different causal questions, not because the methods disagree.

## License

MIT. See `LICENSE`.
