# Data science: late-delivery risk at checkout, and what to do about it

The report shows that late delivery is associated with two fewer review stars. This folder asks what the marketplace can do about it
**before** the order is late:
* score every order at checkout for the risk of arriving after the promised date;
* act on the riskiest ones, by padding the promise or warning the customer;
* put a number on the trade-off.

Data: Olist Brazilian E-Commerce Public Dataset (CC BY-NC-SA 4.0), loaded with the ETL's own `load()`. The modelling
population is the 96,203 delivered orders purchased Jan 2017 - Aug 2018 (the report's analysis window).

[Project overview](../README.md) · [Model card](model_card.md) · [Architecture](../docs/architecture.md) · [Metrics](reports/metrics.json)

> Research and report benchmarks are distinct from a production deployment. Model recommendations require prospective validation before operational adoption.

## Lifecycle

| Stage (CRISP-DM) | Notebook | Key output |
|---|---|---|
| Business and data understanding | [01_eda](notebooks/01_eda.ipynb) | Cost of a late order (4.3 vs 2.3 stars reproduced; customers judge against the promise; repeat purchase 1.80% vs 1.23%); audit; monthly late rate 1-19%; leakage audit by when each field becomes known |
| Data preparation | [`features.py`](features.py) + [tests](../tests/test_features.py) | Checkout-time features; seller history, recent late rates and route delivery time computed only from orders delivered before the purchase (tested for look-ahead) |
| Modelling and evaluation | [02_late_delivery_model](notebooks/02_late_delivery_model.ipynb) | Out-of-time train / validation / test; pre-registered choice; honest test failure and its diagnosis (promise rules changed); 14-month rolling check; drift-robust scorer; calibration, segments, PSI, SHAP |
| Decision and deployment | [03_decision_and_impact](notebooks/03_decision_and_impact.ipynb) | Padding and warning policies against random and blanket alternatives; budget-neutral reallocation; review-star value; sensitivity; A/B test design with power; monitoring plan |

## Results

**The model, out of time.** ROC AUC with 95% bootstrap CIs. Train Jan 2017 - Mar 2018; validation Apr-May 2018;
test Jun-Aug 2018, scored once.

| Scorer | Validation AUC | Test AUC | Test: late orders caught in the riskiest 10% |
|---|---|---|---|
| Rule: short promise | 0.555 | 0.745 | |
| Rule: slack (promise − route's recent delivery time) | 0.708 | 0.782 (0.764-0.797) | |
| Logistic regression, **pre-registered choice** | 0.747 (0.730-0.766) | 0.600 (0.580-0.620) | |
| LightGBM, Optuna-tuned | 0.744 | 0.530 | |
| **Blend: slack rule + mechanism model** (designed after the test result) | | **0.760 (0.743-0.775)** | 32% (lift 3.2×) |

**What happened, and why it matters.**
* **The failure.** The validation winner fell apart in the test months (AUC 0.75 in June to 0.54 in August).
* **Observed mechanism.** The marketplace's observed promise lengths changed: the median promise fell from 27 to 13 days in two months.
  The model had learned what a promise length meant under the old rules.
* **Exploratory response.** Slack, the promise measured against how long the same route currently takes, kept its meaning in every
  period.
* **The evidence across 14 months.** Scoring each month out of time from July 2017:

  | Scorer | Mean AUC, 14 months | AUC, Jun-Aug 2018 (rules changing) |
  |---|---|---|
  | Full logistic model | 0.674 | 0.650 |
  | Slack rule | 0.645 | 0.725 |
  | Blend | **0.688** | **0.729** |

**Policies (test months, 18,603 orders, 672 late).**

| Policy | Simulated promise misses avoided | Average promise added | Review stars per 1,000 orders |
|---|---|---|---|
| +3 days for the riskiest 10% (blend) | 12% | 0.30 days | +16 |
| ... same, random 10% of orders | 5% | 0.30 days | |
| +3 days for every order | 44% | 3.00 days | +58 |
| **Budget-neutral: +3 days riskiest 10%, −1 day safest 30%** | **11% net** | **0** | **+17** |
| Warn the riskiest 10% (if a warning recovers 25-50% of the gap) | 0 | 0 | +5 to +10 |

**Recommendation.** The revised blend was designed after inspecting the test period, so its test AUC is exploratory, not independent confirmation. Run the budget-neutral reallocation as a customer-level randomised test for three months:
* **Primary metric:** late rate. About 680 flagged orders per arm, or 2.2 months.
* **Secondary:** reviews. About 890 per arm, or 2.9 months.
* **Guardrail:** checkout conversion, which needs session logging.

Repeat purchases alone do not pay for longer promises; the case rests on review scores, and the risk on conversion, which
only the test can measure.

## Key figures

![Promise rules changed; slack did not](figures/02-drift-mechanism.png)
![Rolling AUC](figures/02-rolling-auc.png)
![Policy frontier](figures/03-policy-frontier.png)
![Cost of a late order](figures/01-cost-of-late.png)

## Reproduce

Use Python 3.12 in a clean virtual environment. The [research requirements](../requirements-research.txt) include the CI, notebook and report-rebuild dependencies. They are not a version lock; record the resolved environment and raw-data version for each reproduction run.

```bash
python -m venv .venv
# Activate .venv: source .venv/bin/activate (macOS/Linux), or .venv\\Scripts\\Activate.ps1 (PowerShell)
python -m pip install -r requirements-research.txt
python -m pip freeze > environment-local.txt
python -m pytest -q
```

Keep `environment-local.txt` local unless intentionally publishing a reviewed, reproducible environment snapshot. The commands below assume the virtual environment is active.

From the repo root. The notebooks read `olist.zip` from `$OLIST_RAW`, `.raw/`, `etl/.raw/` or `../_raw/`; if none is
found, the ETL's `load()` downloads it.

```bash
ruff check ds tests && pytest -q                      # synthetic-data tests, no raw files needed
python -m jupytext --set-kernel python3 --to ipynb --execute ds/notebooks/01_eda.py                  # ~45 s
python -m jupytext --set-kernel python3 --to ipynb --execute ds/notebooks/02_late_delivery_model.py  # ~4 min
python -m jupytext --set-kernel python3 --to ipynb --execute ds/notebooks/03_decision_and_impact.py  # ~20 s (reads 02's metrics)
```

The `.py` files are the reviewable source (jupytext percent format); the `.ipynb` files are the executed versions.
Headline numbers are written to [`reports/metrics.json`](reports/metrics.json). The model card is in [`model_card.md`](model_card.md).
`dskit/` is the shared helper library used across this portfolio (vendored; tested in `tests/test_dskit.py`).
