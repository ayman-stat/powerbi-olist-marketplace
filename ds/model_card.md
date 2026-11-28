# Model card: late-delivery risk at checkout

[Project overview](../README.md) · [Research and reproduction](README.md) · [Architecture](../docs/architecture.md) · [Recorded metrics](reports/metrics.json)

## Model status and approval boundary

**Status:** independent historical public-data analysis; not approved or deployed for live decisions. Report benchmarks are retained for reproducibility. Challenger recommendations are candidates for prospective validation, not release approvals.

**Evidence boundary:** The blend was designed after inspection of the test months; its AUC and policy results are exploratory. Changing a promise date is not necessarily improving physical delivery speed.

**Release acceptance:** Require a new prospective holdout and experiment; track absolute delivery duration, promised-date misses, conversion and customer experience together. Compare the slack-rule baseline with the blend before promotion.

**Operational ownership:** a real deployment would require named business, data and model-risk owners, documented approval, monitoring and rollback. Thresholds below are proposed operating rules, not evidence that monitoring is running.

---

| | |
|---|---|
| **Scorer** | Blend: the average of two percentile ranks, (1) the slack rule (less slack = riskier) and (2) a regularised logistic "mechanism" model. Platt-mapped to a probability when a level is needed |
| **Mechanism model** | L2 logistic regression (C = 0.5) inside an sklearn `Pipeline`: median imputation, log1p for skewed inputs, scaling. 14 features: slack, the route's recent delivery time, distance, the seller's past late rate and number of past deliveries, network and customer-state late rates (last 30 days), freight / price, weight, volume, items, sellers, checkout weekday and hour |
| **Intended use** | Rank orders at checkout by the risk of arriving after the promised date, to target a promise buffer, a customer warning or a seller nudge for the riskiest share |
| **Not for** | Judging sellers individually (the score is order-level and uses the seller's history only as one input); setting prices; any use without the monthly re-anchoring below |
| **Owner** | Data science, marketplace operations. Review monthly with logistics |
| **Data** | Olist public dataset (CC BY-NC-SA 4.0), delivered orders purchased Jan 2017 - Aug 2018 (96,203). History features also use 2016 deliveries |
| **Label** | Delivered on a later calendar day than the estimated delivery date shown at checkout (the report's `IsLate`). Undelivered orders have no label |

## Features and leakage control

* **Only checkout-time information is used.** Approval time, carrier hand-over, delivery date, order status and reviews
  are excluded. The leakage screen shows the review would score AUC 0.81 alone and the carrier date 0.65.
* **History features count only orders delivered strictly before the purchase timestamp.** These are the seller's past
  late rate (smoothed towards the network rate with 20 pseudo-orders), the recent late rates, and the route's recent
  delivery time (same customer state × seller state, last 60 days, with fallbacks).
* **Tests.** `tests/test_features.py` rewrites outcomes known only after a purchase and checks that its features do not change.
* **Deliberately excluded:** purchase month (it would memorise one-off events), raw promised days and state identities
  (their meaning changed with the promise rules; see below).

## Training and validation design

* **Split.** Train Jan 2017 - Mar 2018, validate Apr-May 2018, test Jun-Aug 2018. There is a two-month gap between
  training and first use, because labels arrive 1-4 weeks after purchase.
* **Candidates.** Two rules, logistic regression, LightGBM default, and LightGBM tuned with Optuna on time-ordered inner
  folds. A selection rule fixed in advance picked the logistic regression on validation.
* **Test failure.** On the test months the pre-registered model failed (AUC 0.600). The diagnosis: the promise rules
  changed (median promise 27 → 13 days, June to August 2018), and the model relied on raw promised days (permutation drop
  0.21 AUC).
* **Monthly check.** Each month from July 2017 was then scored with models trained on orders at least two months older.
  The blend was **designed after the test result**, so its test numbers are optimistic. The earlier months provide additional retrospective checks, not an untouched validation set if used during development. A prospective evaluation is required.

## Performance

| | AUC (95% CI) | PR AUC | Notes |
|---|---|---|---|
| Blend, test Jun-Aug 2018 | 0.760 (0.743-0.775) | 0.100 (base rate 0.036) | Riskiest 10%: precision 11.6%, recall 32%, lift 3.2× |
| Blend, monthly out of time, Jul 2017 - Aug 2018 | mean 0.688, worst month 0.584 | | 0.729 in Jun-Aug 2018 |
| Slack rule, test | 0.782 (0.764-0.797) | 0.131 | Fallback scorer; strongest when promise rules change |
| Pre-registered logistic (all features), test | 0.600 (0.580-0.620) | 0.065 | Not deployed |

## Calibration

* **Raw level.** The raw mechanism model over-predicts the test-period level (11.7% against 3.6%). Seller histories and
  recent late rates still carried the spring 2018 surge.
* **After Platt scaling** on April-May: 5.5% against 3.6%. Decile ordering is correct.
* **Operating rule.** Re-anchor the intercept monthly on the latest matured labels, ideally per region.

## Segment performance (test, blend after Platt)

| Segment | Orders | Late rate | Mean predicted | AUC |
|---|---|---|---|---|
| Southeast | 13,143 | 3.9% | 5.0% | 0.774 |
| South | 2,453 | 1.8% | 4.7% | 0.720 |
| Northeast | 1,640 | 4.8% | 9.9% | 0.704 |
| Central-West | 1,066 | 3.4% | 5.9% | 0.750 |
| North | 301 | 2.0% | 8.2% | 0.827 |
| Same state / same region / cross-region | 7,521 / 4,377 / 6,705 | 5.3% / 2.1% / 2.7% | | 0.775 / 0.764 / 0.765 |

Ranking is consistent across regions. Over-prediction is largest where late rates fell most (North, Northeast).

## Explainability

* **Exact SHAP for the logistic model** (coefficient × centred value, one-hot groups summed). Slack carries 30% of mean
  |SHAP| and is the largest permutation drop (0.20 AUC).
* **Next inputs:** the seller's past late rate (19%), the route's recent delivery time (16%) and distance (10%).
* **Drift warning.** The seller's past late rate is a large SHAP input but adds little to test ranking. It also drifted
  most (PSI 2.7), which is why it should get a shorter, decayed memory.

## Limitations

* The test period is three months and contains a regime change.
* The recommended scorer was designed after seeing the test result.
* Only completed checkouts are observed, so the effect of a longer promise on conversion is unknown.
* Locations are zip-prefix centroids.
* Undelivered orders (about 1% a month) have no label.

## Ethics and fairness

* **Where the score comes from.** It is driven by geography (distance, route time) and the seller's record. Customers in
  the North and Northeast get longer promises under a padding policy, but that reflects real delivery times: their orders
  are late more often.
* **Over-prediction by region.** The score over-predicts more in those regions, so per-region re-anchoring is needed to
  avoid padding them more than their risk warrants.
* **Sellers.** The score should not be used to penalise sellers. New sellers are pulled towards the network rate by
  design, so they are not flagged for lack of history.

## Monitoring and retraining

| What | How often | Trigger |
|---|---|---|
| AUC on matured labels | Weekly | Below 0.65 for two weeks |
| Mean predicted vs observed late rate | Weekly | Ratio outside 0.7-1.4 → re-anchor the intercept |
| PSI of score, slack, promised days, distance | Weekly | Any above 0.25 |
| Late rate in the padded group vs the rest | Weekly | Compare against randomized control, conditional on assignment; raw padded vs unpadded rates are confounded by targeting. |
| Promise-algorithm releases | On release | Always: recalibrate and re-check the slack rule |
| Retraining | Monthly, rolling 12-15 months, one-month label gap | Or after any trigger |
