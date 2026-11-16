# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 · Late-delivery risk at checkout: an out-of-time model
#
# **Summary.** There is no model in the ETL, so this notebook builds one: a score at checkout for the risk that an order
# arrives after its promised date.
#
# **The pre-registered pipeline.** The design is out of time throughout: train Jan 2017 - Mar 2018, validate Apr-May
# 2018, test Jun-Aug 2018 (touched once). The validation pick, by a rule fixed in advance, is a regularised logistic
# regression (AUC 0.747); a tuned LightGBM was not better (ΔAUC −0.003, CI −0.013 to +0.007).
#
# **It failed on the untouched test months.** AUC fell to 0.600, sliding from 0.75 in June to 0.54 in August. The
# one-feature slack rule (promise minus the route's recent delivery time) held 0.78. The cause is in the data: in summer
# 2018 the marketplace changed its promise rules (the median promise fell to 13.4 days by August), so what a given promise
# length meant changed, while slack kept the same meaning in every period.
#
# **A wider check, and a better scorer.** Scoring every month from July 2017 out of time shows the fuller models win most
# ordinary months but break when the promise rules change. A drift-robust scorer, designed after this finding, averages
# the ranks of the slack rule and a mechanism-only logistic model:
# * best 14-month average AUC (0.688), holding 0.73 through the change;
# * 0.760 on the test months (CI 0.743-0.775);
# * 32% of late orders caught in its riskiest 10% (lift 3.2x).
#
# Its probabilities need monthly re-anchoring: the test-period level is over-predicted (5.5% vs 3.6%). The main lesson is
# for production: when the business controls one side of the target (the promise), monitor that lever and build features
# that survive changes to it.

# %%
import os, sys, warnings
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "4")   # share the laptop: other projects run at the same time
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "ds" / "dskit").exists())
sys.path.insert(0, str(ROOT / "ds"))
warnings.simplefilter("ignore")              # library warnings print local paths into the outputs
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from dskit import set_style, PALETTE, headline, savefig, audit, eda, evaluate, explain, select, report
import features as F
from IPython.display import display
set_style(); pd.set_option("display.float_format", lambda v: f"{v:,.4f}"); pd.set_option("display.width", 160)
FIG, METRICS, SEED = ROOT / "ds" / "figures", ROOT / "ds" / "reports" / "metrics.json", 42

import time
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
T_START = time.perf_counter()


def fig_title(fig, title, subtitle=None):
    """Insight title and method subtitle for a multi-panel figure."""
    h = fig.get_figheight()
    fig.suptitle(title, x=0.01, y=1 - 0.04 / h, ha="left", va="top", fontsize=14, fontweight="bold", color=PALETTE["ink"])
    if subtitle:
        fig.text(0.01, 1 - 0.36 / h, subtitle, ha="left", va="top", fontsize=10, color="#5A6478")
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.50 if subtitle else 0.30) / h), pad=0.6)

# %% [markdown]
# ## 1. Data, label and features
#
# There is no model in the ETL to reproduce: the report describes lateness but does not predict it. The parity check for
# this project is the published fact behind it (4.3 stars on time, 2.3 late), reproduced in notebook 01. Here the population
# is every **delivered** order purchased Jan 2017 - Aug 2018, and the label is the report's own `IsLate` (delivered on a
# later calendar day than the estimated date).
#
# | Family | Features | Why |
# |---|---|---|
# | Geography | customer-seller distance (haversine between zip-prefix centroids), same state, route type, customer and seller state, customer latitude/longitude | Distance and destination drive transit time (notebook 01) |
# | The promise | promised days; the route's recent delivery time (last 60 days, same customer x seller state); **slack** = promise - recent route time | Lateness is "actual time > promise"; slack states that mechanism directly |
# | Basket | value, freight, freight/price, weight, volume, heaviest item, items, sellers, products, main category group, payment type, instalments | Heavy, bulky and multi-seller orders take longer |
# | Seller record | seller's past late rate (smoothed towards the network rate with 20 pseudo-orders), number of past deliveries | Some sellers dispatch slowly; new sellers are uncertain |
# | Current conditions | network and customer-state late rate over deliveries completed in the last 30 days | Lateness moves in waves (notebook 01); this lets the model see the current wave |
# | Checkout time | weekday, hour | Weekend and evening orders wait longer for dispatch |
#
# Every history feature counts only orders **delivered strictly before the purchase timestamp**, so it is known at
# checkout (`tests/test_features.py` rewrites later outcomes and checks nothing changes). Purchase month is deliberately
# left out: with 20 months of data it would memorise one-off events (Black Friday 2017, the February-March 2018 surge)
# rather than learn a season.

# %%
d = F.load(ROOT)
allf = F.build(d)
df = allf[allf["delivered"]].copy()
df["late"] = df["late"].astype(int)
df["month"] = df["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
df["customer_region"] = df["customer_state"].map(F.REGION)
print(f"{len(df):,} delivered orders, {len(F.FEATURES)} features ({len(F.NUM_FEATURES)} numeric, {len(F.CAT_FEATURES)} categorical)")
review = df.groupby("late")["review_score"].mean()
assert round(review.loc[0], 1) == 4.3 and round(review.loc[1], 1) == 2.3      # the published fact, same population
display(audit.profile(df[F.FEATURES]).drop(columns=["top"]).style.format(precision=3))

# %% [markdown]
# ## 2. Validation design: out of time, with the drift in plain view
#
# | Period | Purchases | Role |
# |---|---|---|
# | Train | Jan 2017 - Mar 2018 | Fit and tune (inner folds are also time-ordered) |
# | Validation | Apr - May 2018 | Choose the model and fit the calibration |
# | Test | Jun - Aug 2018 | Touched once, at the end |
#
# The model is trained on data up to March and first used in June, two months later, which is realistic: an order's label
# only exists once it has been delivered, typically 1-4 weeks after purchase.

# %%
per = df.groupby("period").agg(orders=("late", "size"), late_rate=("late", "mean"), promised_days=("promised_days", "median"),
                               slack_days=("slack_days", "median"), first=("order_purchase_timestamp", "min"), last=("order_purchase_timestamp", "max"))
per = per.loc[["train", "valid", "test"]]
display(per.style.format({"orders": "{:,}", "late_rate": "{:.2%}", "promised_days": "{:.1f}", "slack_days": "{:.1f}"}))
mar = allf[(allf["order_purchase_timestamp"] >= "2018-03-01") & (allf["order_purchase_timestamp"] < "2018-04-01")]
unlabelled = (mar["order_delivered_customer_date"].isna() | (mar["order_delivered_customer_date"] >= "2018-04-01")).mean()
print(f"Label latency: on 1 April 2018, {unlabelled:.0%} of March orders had not been delivered yet, so a model trained on 31 March "
      "could not have used their labels. Training on purchases to the end of March is therefore slightly optimistic for March; "
      "the two-month gap to the test period removes this problem for the test.")
tr, va, te = (df[df["period"] == p].copy() for p in ["train", "valid", "test"])
levels = F.category_levels(tr)
Xtr, Xva, Xte = (F.model_frame(x, levels) for x in (tr, va, te))
ytr, yva, yte = tr["late"].to_numpy(), va["late"].to_numpy(), te["late"].to_numpy()

# %% [markdown]
# The late rate falls from 8.0% in training to 5.5% in validation and 3.6% in test, and the median slack changes with the
# promise rules. Any model trained on the past will over-predict the level in the test months; the question is whether it
# still **ranks** orders well, which is what targeting needs. Calibration is handled separately (section 6).
#
# ### What a random split would have reported

# %%
a, b = train_test_split(df, test_size=0.25, random_state=SEED, stratify=df["late"])
lv = F.category_levels(a)
m_rand = lgb.LGBMClassifier(**F.LGBM_BASE).fit(F.model_frame(a, lv), a["late"])
m_oot = lgb.LGBMClassifier(**F.LGBM_BASE).fit(Xtr, ytr)
rand_vs_oot = pd.Series({"random 75/25 split (all months mixed)": roc_auc_score(b["late"], m_rand.predict_proba(F.model_frame(b, lv))[:, 1]),
                         "out of time: validation (Apr-May 2018)": roc_auc_score(yva, m_oot.predict_proba(Xva)[:, 1])}, name="ROC AUC")
display(rand_vs_oot.to_frame().style.format("{:.3f}"))

# %% [markdown]
# A random split reports AUC 0.80; the same LightGBM, scored out of time on April-May 2018, reaches 0.76. Mixing months
# lets the model learn each month's wave of lateness from that month's own orders. The honest number is the lower one.

# %% [markdown]
# ## 3. Candidates
#
# | Model | Description |
# |---|---|
# | Rule: short promise | Score = minus promised days (the shorter the promise, the riskier) |
# | Rule: slack | Score = minus slack (promise shorter than the route's recent delivery time = risky): what a logistics analyst would build first |
# | Logistic regression | L2-regularised; log transforms, scaling and one-hot encoding inside an sklearn `Pipeline` |
# | LightGBM (default) | Sensible fixed parameters |
# | LightGBM (tuned) | Optuna on time-ordered inner folds of the training period |
#
# **Decision rule, fixed before the validation results:** the tuned LightGBM is chosen only if a paired bootstrap shows it
# beats the logistic regression on validation (95% CI of the AUC difference above zero); otherwise the simpler logistic
# model is chosen. The test period is scored once, after the choice.
#
# ### Tuning on time-ordered inner folds
#
# Two expanding folds inside the training period: train before Oct 2017 → score Oct-Dec 2017; train before Jan 2018 →
# score Jan-Mar 2018. The objective is ROC AUC (the policy ranks orders), 25 trials at most.

# %%
inner = select.PredefinedSplits(select.expanding_time_splits(tr["order_purchase_timestamp"], [("2017-10-01", "2018-01-01"), ("2018-01-01", "2018-04-01")]))
print("inner folds (train rows, valid rows):", [(len(a_), len(b_)) for a_, b_ in inner.split()])
t0 = time.perf_counter()
best_params, study = select.tune_lgbm(Xtr, ytr, inner, task="binary", n_trials=25, timeout=240, scoring="roc_auc", seed=SEED)
print(f"{len(study.trials)} trials in {time.perf_counter() - t0:.0f} s, best inner AUC {study.best_value:.3f}")
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in best_params.items()})
fig = select.plot_optuna(study, title="LightGBM search on time-ordered folds: the gains are small")
plt.show()

# %%
models = {"Logistic regression": F.logistic_pipeline(), "LightGBM (default)": lgb.LGBMClassifier(**F.LGBM_BASE),
          "LightGBM (tuned)": lgb.LGBMClassifier(**best_params)}
cvt = select.cv_compare(models, Xtr, ytr, inner, scoring=("roc_auc", "average_precision", "neg_brier_score"))
display(cvt)

# %% [markdown]
# ### Fit on the full training period, compare on validation

# %%
fitted = {k: m.fit(Xtr, ytr) for k, m in models.items()}
rules = {"Rule: short promise": lambda x: -x["promised_days"].to_numpy(), "Rule: slack": lambda x: -x["slack_days"].fillna(0).to_numpy()}


def scores(frame, X):
    out = {k: f(frame) for k, f in rules.items()}
    out.update({k: m.predict_proba(X)[:, 1] for k, m in fitted.items()})
    return out


s_va = scores(va, Xva)
mt_va = evaluate.metrics_table(yva, {k: (v - v.min()) / (v.max() - v.min()) if k.startswith("Rule") else v for k, v in s_va.items()}, n_boot=300)
display(mt_va[["AUC", "AUC 95% CI", "PR AUC", "PR AUC 95% CI", "KS"]])
pt = evaluate.paired_auc_test(yva, s_va["LightGBM (tuned)"], s_va["Logistic regression"], n=500)
print(f"Validation, tuned LightGBM vs logistic: delta AUC {pt['delta_auc']:+.3f} (95% CI {pt['ci_low']:+.3f} to {pt['ci_high']:+.3f}), one-sided p = {pt['p_value_one_sided']:.3f}")

# %% [markdown]
# On validation, the logistic regression (AUC 0.747, CI 0.730-0.766) and the tuned LightGBM (0.744) are
# indistinguishable (ΔAUC −0.003, CI −0.013 to +0.007). The default LightGBM is slightly higher (0.758), but tuning on the
# training folds did not carry over: a first sign that the training months do not predict later ones well. By the rule,
# the simpler logistic model is chosen. The slack rule alone reaches 0.708; the short-promise rule only 0.555.

# %%
CHOSEN = "LightGBM (tuned)" if (pt["ci_low"] > 0) else "Logistic regression"
model = fitted[CHOSEN]
print("chosen model:", CHOSEN)

# %% [markdown]
# ## 4. The untouched test period (Jun - Aug 2018)

# %%
s_te = scores(te, Xte)
s_te_norm = {k: (v - v.min()) / (v.max() - v.min()) if k.startswith("Rule") else v for k, v in s_te.items()}
mt_te = evaluate.metrics_table(yte, s_te_norm, n_boot=300)
display(mt_te[["AUC", "AUC 95% CI", "PR AUC", "PR AUC 95% CI", "KS"]])
pt_rule = evaluate.paired_auc_test(yte, s_te_norm["Rule: slack"], s_te[CHOSEN], n=500)
print(f"Test, slack rule vs {CHOSEN}: delta AUC {pt_rule['delta_auc']:+.3f} (95% CI {pt_rule['ci_low']:+.3f} to {pt_rule['ci_high']:+.3f})")
by_month = te.assign(p=s_te[CHOSEN], r=s_te["Rule: slack"]).groupby("month").apply(lambda g: pd.Series({
    "orders": len(g), "late_rate": g["late"].mean(), "promised days (median)": g["promised_days"].median(),
    f"AUC {CHOSEN}": roc_auc_score(g["late"], g["p"]), "AUC slack rule": roc_auc_score(g["late"], g["r"])}))
display(by_month.style.format({"orders": "{:,.0f}", "late_rate": "{:.2%}", "promised days (median)": "{:.1f}"}, precision=3))
slack_platt = LogisticRegression().fit(va[["slack_days"]].fillna(0), yva)          # rule -> probability, so its calibration curve is meaningful
p_rule_te = slack_platt.predict_proba(te[["slack_days"]].fillna(0))[:, 1]            # monotone in slack: same AUC as the rule
fig = evaluate.plot_binary_panel(yte, {CHOSEN: s_te[CHOSEN], "LightGBM (tuned)" if CHOSEN != "LightGBM (tuned)" else "Logistic regression":
                                       s_te["LightGBM (tuned)" if CHOSEN != "LightGBM (tuned)" else "Logistic regression"],
                                       "Rule: slack (Platt on validation)": p_rule_te},
                                 suptitle=f"Test period (Jun-Aug 2018): the validation winner falls to AUC {roc_auc_score(yte, s_te[CHOSEN]):.2f}; the one-feature slack rule holds {roc_auc_score(yte, s_te['Rule: slack']):.2f}")
savefig(fig, "02-test-panel", FIG); plt.show()

# %% [markdown]
# The pre-registered model fails on the test months:
# * Its AUC drops to 0.600 (CI 0.580-0.620), sliding from 0.75 in June to 0.54 in August.
# * It predicts a 10% late rate where 3.6% actually happen.
# * The slack rule scores 0.782 (CI 0.764-0.797), 0.18 higher (CI +0.155 to +0.206).
# * Even the short-promise rule, nearly useless on validation (0.555), scores 0.745 and beats every model.
#
# Something changed in what the inputs mean.
#
# ## 5. Why it failed: the promise rules changed
#
# Three pieces of evidence, all from the data.

# %%
psi_tab = eda.stability(tr, te, F.FEATURES)
psi_tab.index = [F.FEATURE_LABELS[i] for i in psi_tab.index]
display(psi_tab.head(8))
perm_chosen = explain.permutation_table(model, Xte, yte, scoring="roc_auc", n_repeats=3, seed=SEED, labels=F.FEATURE_LABELS)
display(perm_chosen.head(6)[["label", "drop_mean", "drop_std"]].rename(columns={"drop_mean": "AUC drop when shuffled (test)"}).style.format(precision=4))
bands = {"promised_days": [0, 10, 15, 20, 25, 30, 200], "slack_days": [-100, 0, 3, 6, 10, 15, 200]}
curves = {}
for col, edges in bands.items():
    cut = pd.cut(df[col], edges)
    curves[col] = df.assign(band=cut).pivot_table(index="band", columns="period", values="late", aggfunc="mean", observed=True)[["train", "valid", "test"]]
display(pd.concat({"promised days": curves["promised_days"], "slack (promise - route's recent delivery time)": curves["slack_days"]}).style.format("{:.1%}"))
rho = {c: {p: curves[c][p].corr(pd.Series(range(len(curves[c])), index=curves[c].index), method="spearman") for p in ["train", "valid", "test"]} for c in curves}
print("Spearman correlation of late rate with band order (negative = longer promise / more slack is safer):")
print(pd.DataFrame(rho).round(2).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
for ax, col, lab in [(axes[0], "promised_days", "Promised days"), (axes[1], "slack_days", "Slack: promise minus the route's recent delivery time, days")]:
    cv = curves[col]
    for per_, c in [("train", PALETTE["grey"]), ("valid", PALETTE["amber"]), ("test", PALETTE["teal"])]:
        ax.plot(range(len(cv)), cv[per_] * 100, marker="o", color=c, lw=2, label={"train": "Train (Jan 2017 - Mar 2018)", "valid": "Validation (Apr-May 2018)",
                                                                                 "test": "Test (Jun-Aug 2018)"}[per_])
    ax.set_xticks(range(len(cv)), [str(i).replace("(", "").replace("]", "").replace(", ", " to ") for i in cv.index], fontsize=8.5)
    ax.set(xlabel=lab, title=f"Late rate by {lab.split(':')[0].lower()}")
axes[0].set_ylabel("Late orders, %")
axes[0].legend(fontsize=8.5)
fig_title(fig, "What a promise length means changed in 2018; slack meant the same thing in every period",
          "Delivered orders. Left: in training, mid-length promises were as risky as short ones; in the test months only short promises are. Right: the ordering by slack is stable.")
savefig(fig, "02-drift-mechanism", FIG); plt.show()

# %% [markdown]
# 1. **The promise rules changed.** The median promise fell from 27 days in June to 13 days in August 2018 (PSI of
#    promised days, train vs test: 0.45). In training, promises of 15-30 days were about as risky as short ones; in the
#    test months only promises under 10 days are risky, and long ones are very safe. A model that learned the old meaning
#    of "promised days" ranks the new orders wrongly.
# 2. **The model leaned on exactly that input.** On the test months, shuffling promised days costs the pre-registered
#    model 0.21 AUC, more than all other features combined; the state identities come next.
# 3. **Slack kept its meaning.** The late rate falls monotonically with slack in all three periods (rank correlation −1.0
#    in each), even as its level moves. Slack measures the promise against what deliveries on that route currently take,
#    so it adjusts when either side moves.
#
# The history features drifted too: seller's past late rate PSI 2.7, network late rate 2.2. February-March 2018 filled
# seller histories with late orders, which inflates predicted levels; section 7 deals with this.
#
# ## 6. A wider check: every month from July 2017, out of time
#
# The test conclusion rests on three months. To see whether it is a fluke, score **each month** from July 2017 to August
# 2018 with models trained on all orders purchased at least two months earlier (the month in between is left out because
# its labels would not yet be complete). Four scorers:
#
# * the slack rule;
# * the full logistic model (all features, the validation winner's design);
# * a **mechanism model**: logistic regression on features whose meaning does not depend on how the promise is set
#   (slack, the route's recent delivery time, distance, the seller's record, current late rates, basket size, checkout
#   time), dropping raw promised days and the state identities;
# * a **blend**: the average of the slack rule's rank and the mechanism model's rank.
#
# The mechanism model and the blend were designed **after** seeing the test result, so their test-period numbers are not
# an unbiased estimate. The 11 months before the test period are a fairer comparison, and the pilot in notebook 03 is the
# real test.

# %%
roll = []
for m in pd.date_range("2017-07-01", "2018-08-01", freq="MS"):
    trn_m, tst_m = df[df["month"] < m - pd.DateOffset(months=1)], df[df["month"] == m]
    lv = F.category_levels(trn_m)
    full = F.logistic_pipeline().fit(F.model_frame(trn_m, lv), trn_m["late"])
    mech = F.logistic_pipeline(features=F.MECH_FEATURES).fit(F.model_frame(trn_m, lv)[F.MECH_FEATURES], trn_m["late"])
    Xm = F.model_frame(tst_m, lv)
    p_mech = mech.predict_proba(Xm[F.MECH_FEATURES])[:, 1]
    roll.append({"month": m, "orders": len(tst_m), "late rate": tst_m["late"].mean(), "Slack rule": roc_auc_score(tst_m["late"], -tst_m["slack_days"]),
                 "Full logistic": roc_auc_score(tst_m["late"], full.predict_proba(Xm)[:, 1]), "Mechanism model": roc_auc_score(tst_m["late"], p_mech),
                 "Blend (rule + mechanism)": roc_auc_score(tst_m["late"], F.blend_score(tst_m["slack_days"], p_mech))})
roll = pd.DataFrame(roll).set_index("month")
SC = ["Slack rule", "Full logistic", "Mechanism model", "Blend (rule + mechanism)"]
summ = pd.DataFrame({"mean, 14 months": roll[SC].mean(), "mean, Jul 2017 - May 2018": roll.loc[:"2018-05-01", SC].mean(),
                     "mean, Jun - Aug 2018": roll.loc["2018-06-01":, SC].mean(), "worst month": roll[SC].min(),
                     "months best of the four": roll[SC].idxmax(axis=1).value_counts().reindex(SC).fillna(0)})
display(summ.style.format({c: "{:.3f}" for c in summ.columns if c != "months best of the four"} | {"months best of the four": "{:.0f}"}))

fig, ax = plt.subplots(figsize=(12, 4.6))
for k, c in zip(SC, [PALETTE["grey"], PALETTE["light"], PALETTE["teal"], PALETTE["navy"]]):
    ax.plot(roll.index, roll[k], marker="o", ms=4, color=c if k != "Full logistic" else PALETTE["amber"], lw=2.4 if k.startswith("Blend") else 1.6, label=k)
ax.axvspan(pd.Timestamp("2018-05-20"), pd.Timestamp("2018-08-15"), color=PALETTE["coral"], alpha=0.08, lw=0)
ax.text(pd.Timestamp("2018-07-01"), 0.81, "promise rules\nchanging", ha="center", fontsize=9, color=PALETTE["coral"])
ax.axhline(0.5, color=PALETTE["grey"], lw=0.8, ls=":")
ax.set(ylabel="ROC AUC in the month", ylim=(0.5, 0.85))
ax.legend(fontsize=8.5, ncol=2, loc="lower left")
headline(ax, "Models win most months, but only the slack rule and the blend survive the change in promise rules",
         "Each month scored by models trained on orders at least two months older. Mechanism model and blend designed after the test result.")
savefig(fig, "02-rolling-auc", FIG); plt.show()

# %% [markdown]
# * **Ordinary months.** From July 2017 to May 2018, the three model-based scorers average AUC 0.677-0.689 against 0.624
#   for the slack rule alone.
# * **Promise-rule change.** In June-August 2018 the full logistic model falls to 0.650 and the mechanism model to 0.677,
#   while the slack rule rises to 0.725.
# * **The blend takes the best of both:** the highest 14-month mean (0.688), 0.729 through the change, and a worst month
#   (0.584) close to the best of the four (0.587).
#
# This comparison is fairer than a single test split, but not clean: the mechanism model and the blend were designed after
# the test result. The randomised test proposed in notebook 03 is the real test.

# %% [markdown]
# ## 7. The scorer to use, and its calibration
#
# Fit the mechanism model on the training period (as the original candidates were), blend it with the slack rule, and
# score validation and test. For expected-value arithmetic the blend's rank is mapped to a probability with a logistic
# (Platt) fit on the validation months.

# %%
mech = F.logistic_pipeline(features=F.MECH_FEATURES).fit(Xtr[F.MECH_FEATURES], ytr)
for frame, X in ((tr, Xtr), (va, Xva), (te, Xte)):
    frame["p_mech"] = mech.predict_proba(X[F.MECH_FEATURES])[:, 1]
    frame["blend"] = F.blend_score(frame["slack_days"], frame["p_mech"])
platt = LogisticRegression().fit(va[["blend"]], yva)
te["p_blend"] = platt.predict_proba(te[["blend"]])[:, 1]
final_tab = evaluate.metrics_table(yte, {"Blend (rule + mechanism)": te["blend"].to_numpy(), "Mechanism model": te["p_mech"].to_numpy(),
                                         "Rule: slack": s_te_norm["Rule: slack"], f"{CHOSEN} (pre-registered)": s_te[CHOSEN]}, n_boot=300)
display(final_tab[["AUC", "AUC 95% CI", "PR AUC", "PR AUC 95% CI", "KS"]])
cal = pd.DataFrame({k: {"mean predicted": v.mean(), "observed": yte.mean(), "Brier": brier_score_loss(yte, v)} for k, v in
                    {"Mechanism model (raw)": te["p_mech"].to_numpy(), "Blend, Platt on validation": te["p_blend"].to_numpy(),
                     f"{CHOSEN} (raw)": s_te[CHOSEN]}.items()}).T
display(cal.style.format({"mean predicted": "{:.2%}", "observed": "{:.2%}", "Brier": "{:.4f}"}))

# %%
monthly = pd.concat([va.assign(p=platt.predict_proba(va[["blend"]])[:, 1]), te.assign(p=te["p_blend"])]).groupby("month").agg(
    observed=("late", "mean"), predicted=("p", "mean"))
monthly_raw = pd.concat([tr, va, te]).groupby("month").agg(observed=("late", "mean"), mech=("p_mech", "mean"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
a1.plot(monthly_raw.index, monthly_raw["observed"] * 100, color=PALETTE["coral"], marker="o", ms=4, label="Observed late rate")
a1.plot(monthly_raw.index, monthly_raw["mech"] * 100, color=PALETTE["navy"], marker="o", ms=4, label="Mechanism model, mean predicted (raw)")
a1.plot(monthly.index, monthly["predicted"] * 100, color=PALETTE["teal"], marker="s", ms=5, label="Blend, Platt on validation")
for (s_, e_), c in [(("2017-01-01", "2018-03-31"), PALETTE["light"]), (("2018-04-01", "2018-05-31"), PALETTE["amber"]), (("2018-06-01", "2018-08-31"), PALETTE["teal"])]:
    a1.axvspan(pd.Timestamp(s_), pd.Timestamp(e_), color=c, alpha=0.15, lw=0)
a1.set(ylabel="Late orders, %", title="Level: observed vs predicted by purchase month")
a1.legend(fontsize=8.5, loc="upper left")
ct = evaluate.calibration_table(yte, te["p_blend"].to_numpy(), 10)
a2.plot(ct["predicted"] * 100, ct["observed"] * 100, marker="o", color=PALETTE["teal"], label="Blend, Platt on validation")
lim = max(ct["predicted"].max(), ct["observed"].max()) * 110
a2.plot([0, lim], [0, lim], ls="--", color=PALETTE["grey"], lw=1, label="perfect")
a2.set(xlabel="Mean predicted, % (decile)", ylabel="Observed late rate, %", title="Test-period reliability (deciles)")
a2.legend(fontsize=8.5)
fig_title(fig, "The ranking holds; the level must be re-anchored every month because lateness moves in waves",
          "Mechanism model trained Jan 2017 - Mar 2018; blend calibrated on Apr-May 2018; test Jun-Aug 2018.")
savefig(fig, "02-calibration-drift", FIG); plt.show()

# %% [markdown]
# **Ranking holds.** The blend scores AUC 0.760 on the test months (CI 0.743-0.775), with PR AUC 0.100 against a 3.6%
# base rate.
#
# **The level does not.**
# * The raw mechanism model over-predicts badly (11.7% against 3.6%): seller histories and recent late rates still carry
#   the spring 2018 surge.
# * Platt scaling on April-May brings the blend down to 5.5%, still too high because the late rate fell again in June.
#   The deciles are in the right order but sit below the diagonal.
#
# For actions that rank orders (pad or warn the riskiest x%) this does not matter. For expected-value arithmetic, the
# level should be re-anchored monthly on the latest matured labels with a one-parameter intercept update.

# %% [markdown]
# ## 8. Segment performance and drift of the scorer

# %%
seg_region = evaluate.segment_performance(te, "customer_region", "late", "p_blend", min_n=300)
seg_route = evaluate.segment_performance(te, "route", "late", "p_blend", min_n=300)
display(pd.concat({"customer region": seg_region, "route": seg_route}).style.format(
    {"rows": "{:,.0f}", "base_rate": "{:.2%}", "mean_pred": "{:.2%}", "calibration_ratio": "{:.2f}", "auc": "{:.3f}"}))
psi_mech = eda.stability(tr, te, F.MECH_FEATURES)
psi_mech.index = [F.FEATURE_LABELS[i] for i in psi_mech.index]
display(psi_mech.head(6))
score_psi = eda.psi(tr["p_mech"], te["p_mech"])
print(f"PSI of the mechanism model's score, train vs test: {score_psi:.3f}; PSI of promised days: "
      f"{eda.psi(tr['promised_days'], te['promised_days']):.3f}; of slack: {eda.psi(tr['slack_days'], te['slack_days']):.3f}")

# %% [markdown]
# The ranking holds in every region and route (AUC 0.70-0.83); calibration does not. The blend over-predicts least in the
# Southeast (ratio 1.3, two-thirds of orders) and most in the North (4.1, on 301 orders), where late rates fell furthest.
# Same-state orders are well calibrated (0.96). A per-region intercept in the monthly re-anchoring would fix most of this.
# Among the mechanism features, the history-based ones drifted most (seller's past late rate PSI 2.7, network late rate
# 2.2). The score itself sits at the edge of the "monitor" band (PSI 0.25), which is the trigger for a recalibration.

# %% [markdown]
# ## 9. What drives the mechanism model (SHAP), cross-checked with permutation importance
#
# For a logistic model SHAP is exact: each feature's contribution is its coefficient times its (transformed) distance
# from the training average, in log-odds.

# %%
Xs = Xte.sample(3000, random_state=SEED)
e = F.linear_shap(mech, Xtr[F.MECH_FEATURES].sample(5000, random_state=SEED), Xs[F.MECH_FEATURES])
e.feature_names = [F.FEATURE_LABELS[f] for f in e.feature_names]
imp = explain.shap_importance(e)
display(imp.head(8).style.format({"mean_abs_shap": "{:.4f}", "share": "{:.1%}"}))
fig = explain.plot_shap_beeswarm(e, max_display=12, title=f"{imp.index[0]} and {imp.index[1].lower()} drive the mechanism model",
                                 subtitle="SHAP (exact, logistic model) on 3,000 test-period orders, log-odds. Colour = feature value; right = more likely late.")
savefig(fig, "02-shap", FIG); plt.show()
fig = explain.plot_shap_dependence(e, list(imp.index[:6]), ncols=3, title="How the top drivers move the risk (SHAP, log-odds)")
plt.show()
i_ex = int(np.argmax(mech.predict_proba(Xs[F.MECH_FEATURES])[:, 1]))
fig = explain.plot_shap_waterfall(e, i_ex, "The riskiest sampled order: why the mechanism model flags it (log-odds)")
plt.show()
perm = explain.permutation_table(mech, Xte[F.MECH_FEATURES], yte, scoring="roc_auc", n_repeats=3, seed=SEED, labels=F.FEATURE_LABELS)
cross = perm[["label", "drop_mean"]].rename(columns={"drop_mean": "AUC drop when shuffled"}).head(8)
cross["SHAP rank"] = cross["label"].map({f: i + 1 for i, f in enumerate(imp.index)})
display(cross.style.format({"AUC drop when shuffled": "{:.4f}"}))

# %% [markdown]
# * **Slack dominates:** 30% of mean |SHAP| and by far the largest permutation drop (0.20 AUC). Short or negative slack
#   pushes risk up steeply.
# * **The seller's past late rate** is the second-largest input (19%), yet shuffling it barely changes test-period
#   ranking. Its distribution shifted the most (PSI 2.7) after the spring 2018 surge, so it mostly moves the level, which
#   is why the raw model over-predicts. A shorter, decayed memory (for example the last 90 days) is the obvious fix.
# * **Next come** the route's recent delivery time and distance. The network late rate partly offsets slack: high recent
#   lateness is already reflected in the route's recent delivery time.
# * **Basket size** matters only at the margins (heavy items, multi-seller orders).

# %% [markdown]
# ## 10. From scores to actions: the top of the list

# %%
thr = evaluate.threshold_table(yte, te["blend"].to_numpy(), shares=[0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50])
thr["lift"] = thr["precision"] / yte.mean()
display(thr[["target_share", "alerts", "tp", "precision", "recall", "lift"]].style.format(
    {"target_share": "{:.0%}", "alerts": "{:,}", "tp": "{:,}", "precision": "{:.1%}", "recall": "{:.1%}", "lift": "{:.1f}x"}))

# %%
elapsed = time.perf_counter() - T_START
report.update_metrics(str(METRICS), "02_model", {
    "pre_registered_choice": CHOSEN, "best_params": best_params, "rows": {"train": len(tr), "valid": len(va), "test": len(te)},
    "late_rate": {"train": float(ytr.mean()), "valid": float(yva.mean()), "test": float(yte.mean())},
    "random_split_auc": float(rand_vs_oot.iloc[0]), "oot_valid_auc_default_lgbm": float(rand_vs_oot.iloc[1]),
    "valid": {k: {"auc": float(mt_va.loc[k, "AUC"]), "auc_ci": mt_va.loc[k, "AUC 95% CI"], "pr_auc": float(mt_va.loc[k, "PR AUC"])} for k in mt_va.index},
    "test": {k: {"auc": float(mt_te.loc[k, "AUC"]), "auc_ci": mt_te.loc[k, "AUC 95% CI"], "pr_auc": float(mt_te.loc[k, "PR AUC"])} for k in mt_te.index},
    "test_final": {k: {"auc": float(final_tab.loc[k, "AUC"]), "auc_ci": final_tab.loc[k, "AUC 95% CI"], "pr_auc": float(final_tab.loc[k, "PR AUC"])}
                   for k in final_tab.index},
    "valid_lgbm_vs_logistic": pt, "test_slack_rule_vs_chosen": pt_rule,
    "rolling_auc_summary": summ.drop(columns="months best of the four").to_dict(orient="index"),
    "calibration_test": cal.to_dict(orient="index"), "platt_blend": {"coef": float(platt.coef_[0, 0]), "intercept": float(platt.intercept_[0])},
    "psi_promised_days": float(eda.psi(tr["promised_days"], te["promised_days"])), "psi_slack": float(eda.psi(tr["slack_days"], te["slack_days"])),
    "score_psi_mech": score_psi, "top10pct_recall_test": float(thr.loc[thr["target_share"] == 0.10, "recall"].iloc[0]),
    "top10pct_precision_test": float(thr.loc[thr["target_share"] == 0.10, "precision"].iloc[0]), "runtime_seconds": elapsed,
})
print(f"metrics saved; runtime {elapsed / 60:.1f} min")

# %% [markdown]
# ## 11. Limitations and what I would do next
#
# **Limitations**
# * The test period is three months long and contains a regime change. The recommended scorer was designed after seeing
#   it, so its test AUC is optimistic and needs confirmation on new data.
# * Labels exist only for delivered orders; about 1% a month are still in transit or lost at the end of the data.
# * Probabilities are not stable across regime changes. Without monthly re-anchoring, only the rankings are reliable.
# * The data contain only completed checkouts, so nothing here measures how a longer promise affects conversion.
# * Locations are zip-prefix centroids, so distances are approximate (a few km).
#
# **What I would do next**
# * Give the seller history a shorter, decayed memory and re-test calibration.
# * Ask logistics for the promise algorithm's change log and add a "promise-rule version" flag to monitoring, so any
#   change triggers a recalibration.
# * Retrain monthly on a rolling 12-15 months, with the one-month label gap used in section 6, and keep the slack rule as
#   a fallback scorer.
# * Model delivery time itself (quantile or survival regression on days to delivery), so the promise can be set from a
#   target on-time probability instead of being padded afterwards.
