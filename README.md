# E-commerce Marketplace Intelligence | Delivery Risk & Seller Analytics

[![ci](https://github.com/ayman-stat/powerbi-olist-marketplace/actions/workflows/ci.yml/badge.svg)](https://github.com/ayman-stat/powerbi-olist-marketplace/actions/workflows/ci.yml)

A five-page executive report on 100K real orders from Brazil's largest department-store marketplace: growth, delivery, retention and seller concentration.

**Domain:** E-commerce / marketplace  ·  **Built with:** Power BI Desktop (PBIP, PBIR, TMDL), DAX, Python  ·  **Author:** [Mohamed Ayman](https://mohamedaymanstat.vercel.app)

![Executive summary](docs/img/01-executive-summary.png)

## Decision context

Identify delivery risk at checkout and assess promise-date policies under operational constraints.

**Evidence boundary:** Review-score differences are observational associations. Promise-padding results are offline policy simulations, not realized delivery improvements; padding changes the promise rather than necessarily speeding delivery.

**Release gate:** Monitor promise policy drift, delivery speed, customer conversion and customer experience; test policy changes prospectively before rollout.

This is an independent public-data case study, not a deployed client system. See the [architecture and reproducibility guide](docs/architecture.md) and the [model card](ds/model_card.md).

## What the data says

- GMV rose 137% in Jan-Aug 2018 on order volume, while on-time delivery slipped 4.2 points to 92.3%.
- Late orders are associated with two fewer review stars: 4.3 when on time, 2.3 when late.
- 97% of customers buy once; just 0.5% of each monthly cohort returns the next month.
- The top 10% of sellers generate 67% of GMV: a concentration risk worth managing.

## Pages

| Page | Preview |
|---|---|
| 1. Executive summary | <img src="docs/img/01-executive-summary.png" width="420"> |
| 2. Delivery & experience | <img src="docs/img/02-delivery-experience.png" width="420"> |
| 3. Customers & retention | <img src="docs/img/03-customers-retention.png" width="420"> |
| 4. Sellers & categories | <img src="docs/img/04-sellers-categories.png" width="420"> |
| 5. About & method | <img src="docs/img/05-about-method.png" width="420"> |

## Model and DAX

- Star schema: order and order-line facts at different grains sharing conformed dimensions.
- Calculation group `Time Comparison` (Current, PY, YoY %) applied to any measure.
- DAX user-defined functions `PctChange` and `DeltaLabel` for consistent ▲/▼ captions.
- Cohort retention matrix, Azure map, gradient-shaded bars and conditional formatting.

## Data science

A late-delivery risk score at checkout, and a policy to act on it ([ds/README](ds/README.md), [model card](ds/model_card.md)):

- [01 · EDA](ds/notebooks/01_eda.ipynb): reproduces the two-star cost of a late order and shows customers grade against the promise. The late rate swings from 1% to 19% a month. Includes a leakage audit.
- [02 · Late-delivery model](ds/notebooks/02_late_delivery_model.ipynb): out-of-time validation. The pre-registered model failed when Olist changed its promise rules in mid-2018; the notebook diagnoses why. A drift-robust scorer reaches test AUC 0.76 and catches 32% of late orders in the riskiest 10%.
- [03 · Decision and impact](ds/notebooks/03_decision_and_impact.ipynb): moving promise days from the safest orders to the riskiest reduces the simulated share of orders missing their promise by 11% with no change in the average promise. Includes an A/B test design and a monitoring plan.

## Design

- Identity: **Consulting**: navy top bar with page navigator, teal highlight, one KPI band with dividers and delta captions.
- Every page states its finding as the title, names its source in the footer and uses readable field names.
- Value-driven colour (gradients) on bars, conditional formatting in tables, numbers right-aligned under right-aligned headers.
- Each report in this portfolio has its own visual identity; see the other repos linked below.

## Data

- [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): ~100K real orders, Sep 2016 - Aug 2018; analysis window Jan 2017 - Aug 2018 (complete months). Licence: CC BY-NC-SA 4.0.

The derived CSVs in `data/` are built by `etl/build_data.py` and keep the source licence above.

## How to run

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

## More in this portfolio

- [Retail Bank Campaign Strategy](https://github.com/ayman-stat/powerbi-bank-campaign-strategy): Banking / direct marketing
- [CVM Command Centre: retention, churn and offer experiments](https://github.com/ayman-stat/powerbi-cvm-experiments): CVM / retention / experimentation
- [Retail Network Performance](https://github.com/ayman-stat/powerbi-retail-network): Retail / store operations
- [Card Portfolio & Risk](https://github.com/ayman-stat/powerbi-card-portfolio-risk): Payments / cards / credit risk
- [Telecom Churn & Subscriber Value](https://github.com/ayman-stat/powerbi-telecom-churn-value): Telecom / CVM

---
Mohamed Ayman, Senior Data Scientist  ·  [Portfolio](https://mohamedaymanstat.vercel.app)  ·  [GitHub](https://github.com/ayman-stat)  ·  [LinkedIn](https://www.linkedin.com/in/mohamed-ghareb/)
