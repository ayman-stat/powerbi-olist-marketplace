# E-commerce Marketplace Intelligence

**Delivery risk, model drift and promise-date policies** · E-commerce / Marketplace

[![ci](https://github.com/ayman-stat/powerbi-olist-marketplace/actions/workflows/ci.yml/badge.svg)](https://github.com/ayman-stat/powerbi-olist-marketplace/actions/workflows/ci.yml) · [Research notebooks](ds/README.md) · [Model card](ds/model_card.md) · [Architecture](docs/architecture.md) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/olist-marketplace-performance) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV](https://mohamedaymanstat.vercel.app/resume.pdf)

**Business question:** Which orders are likely to miss their delivery promise at checkout, and how should promise dates be set?

| Dataset / evidence | Scale or validation | Headline result |
| :--- | :--- | :--- |
| ~100K historical orders | 0.600 AUC pre-registered model on test | 0.760 AUC exploratory post-test blend |

**Recommendation:** A change in promise rules coincided with model failure. The revised blend is exploratory because it was designed after seeing the test results. A prospective holdout is needed.

> **Evidence type: public data.** Olist Brazilian E-Commerce Public Dataset (~100K orders, Sep 2016 - Aug 2018). Results are historical analyses or offline simulations unless explicitly identified as randomized experimental estimates. No client or employer data is used, and no deployment is claimed.

[![Executive summary — report preview](docs/img/01-executive-summary.png)](docs/img/01-executive-summary.png)

**Explore:** [Key findings](#key-findings) · [Research workflow](#research-workflow) · [Research evidence](#research-evidence) · [Dashboard gallery](#dashboard-gallery) · [Reproduce the report](#reproduce-the-report) · [Engineering checks](#engineering-checks)

## Decision context

Identify delivery risk at checkout and assess promise-date policies under operational constraints.

**Evidence boundary:** Review-score differences are observational associations. Promise-padding results are offline policy simulations, not realized delivery improvements; padding changes the promise rather than necessarily speeding delivery.

**Release gate:** Monitor promise policy drift, delivery speed, customer conversion and customer experience; test policy changes prospectively before rollout.

This is an independent public-data case study, not a deployed client system. See the [architecture and reproducibility guide](docs/architecture.md) and the [model card](ds/model_card.md).

## Key findings

- GMV rose 137% in Jan-Aug 2018 on order volume, while on-time delivery slipped 4.2 points to 92.3%.
- Late orders are associated with two fewer review stars: 4.3 when on time, 2.3 when late.
- 97% of customers buy once; just 0.5% of each monthly cohort returns the next month.
- The top 10% of sellers generate 67% of GMV: a concentration risk worth managing.

## Semantic model and business intelligence

- Star schema: order and order-line facts at different grains sharing conformed dimensions.
- Calculation group `Time Comparison` (Current, PY, YoY %) applied to any measure.
- DAX user-defined functions `PctChange` and `DeltaLabel` for consistent ▲/▼ captions.
- Cohort retention matrix, Azure map, gradient-shaded bars and conditional formatting.

## Research workflow

A late-delivery risk score at checkout, and a policy to act on it ([ds/README](ds/README.md), [model card](ds/model_card.md)):

- [01 · EDA](ds/notebooks/01_eda.ipynb): reproduces the two-star association with late delivery and shows customers grade against the promise. The late rate swings from 1% to 19% a month. Includes a leakage audit.
- [02 · Late-delivery model](ds/notebooks/02_late_delivery_model.ipynb): out-of-time validation. The pre-registered model failed during a mid-2018 change in observed promise lengths; the notebook investigates the mechanism. An exploratory post-test scorer reaches AUC 0.76 on those same test months and catches 32% of late orders in the riskiest 10%.
- [03 · Decision and impact](ds/notebooks/03_decision_and_impact.ipynb): two offline policy simulations on historical orders. Adding 3 days to the riskiest 10% avoids 12% of late orders at +0.3 promise-days per order on average; a budget-neutral move (+3 days for the riskiest 10%, -1 day for the safest 30%) cuts late orders by a net 11% (82 avoided, 8 created) with no change in the average promise. Includes an A/B test design and a monitoring plan.

## Research evidence

| Drift mechanism | Policy frontier |
| :---: | :---: |
| [![Drift mechanism](ds/figures/02-drift-mechanism.png)](ds/figures/02-drift-mechanism.png) | [![Policy frontier](ds/figures/03-policy-frontier.png)](ds/figures/03-policy-frontier.png) |

## Dashboard gallery

| Page | Preview |
|---|---|
| 1. Executive summary | <img src="docs/img/01-executive-summary.png" width="420"> |
| 2. Delivery & experience | <img src="docs/img/02-delivery-experience.png" width="420"> |
| 3. Customers & retention | <img src="docs/img/03-customers-retention.png" width="420"> |
| 4. Sellers & categories | <img src="docs/img/04-sellers-categories.png" width="420"> |
| 5. About & method | <img src="docs/img/05-about-method.png" width="420"> |

## Design

- Identity: **Consulting**: navy top bar with page navigator, teal highlight, one KPI band with dividers and delta captions.
- Every page states its finding as the title, names its source in the footer and uses readable field names.
- Value-driven colour (gradients) on bars, conditional formatting in tables, numbers right-aligned under right-aligned headers.
- Each report in this portfolio has its own visual identity; see the other repos linked below.

## Data

- [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): ~100K real orders, Sep 2016 - Aug 2018; analysis window Jan 2017 - Aug 2018 (complete months). Licence: CC BY-NC-SA 4.0.

The derived CSVs in `data/` are built by `etl/build_data.py` and keep the source licence above.

## Reproduce the report

1. Open `OlistMarketplace.pbip` in Power BI Desktop (October 2026 or later; PBIR and DAX user-defined functions).
2. Refresh. The model reads `data/*.csv` straight from this GitHub repo (parameter `DataSource` = GitHub), so no setup or gateway is needed.
3. To rebuild everything from source:

```bash
pip install pandas numpy scikit-learn scipy openpyxl xlrd pyarrow
python etl/build_data.py      # source data -> data/*.csv (and models, where relevant)
python build/model.py         # writes the TMDL semantic model
python build/report.py        # writes the PBIR report
```

The report and model are generated from code (`build/`, using a shared design toolkit), so every visual, measure and page is reviewable in a diff.

## Engineering checks

```bash
python -m pip install -r requirements-ci.txt
ruff check ds tests
pytest -q
```

These synthetic-data checks do not regenerate the datasets, execute all research notebooks, or validate the Power BI report in Desktop. For the full data-science workflow, follow [ds/README.md](ds/README.md).

## Limitations

- Olist data is anonymised; company names in reviews were replaced by the source.
- Revenue is GMV (price + freight) as recorded; refunds are not in the data.

## Related case studies

- [Retail Bank Campaign Strategy](https://github.com/ayman-stat/powerbi-bank-campaign-strategy): Banking / direct marketing
- [CVM Command Centre: retention, churn and offer experiments](https://github.com/ayman-stat/powerbi-cvm-experiments): CVM / retention / experimentation
- [Retail Network Performance](https://github.com/ayman-stat/powerbi-retail-network): Retail / store operations
- [Card Portfolio & Risk](https://github.com/ayman-stat/powerbi-card-portfolio-risk): Payments / cards / credit risk
- [Telecom Churn & Subscriber Value](https://github.com/ayman-stat/powerbi-telecom-churn-value): Telecom / CVM

---
## Work with me

Mohamed Ayman, Senior Data Scientist: customer analytics, experimentation and applied statistics. Open to senior roles (remote, or relocating to KSA, UAE or Qatar), part-time contracts and scoped projects.

[Hire me](https://mohamedaymanstat.vercel.app/hire) · [Consulting services](https://mohamedaymanstat.vercel.app/services) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/olist-marketplace-performance) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV (PDF)](https://mohamedaymanstat.vercel.app/resume.pdf) · [LinkedIn](https://www.linkedin.com/in/mohamed-ghareb/) · [GitHub](https://github.com/ayman-stat)
