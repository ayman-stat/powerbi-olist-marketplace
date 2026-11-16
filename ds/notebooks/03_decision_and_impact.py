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
# # 03 · From risk scores to a delivery promise policy
#
# **Summary.** Three ways to act on the risk score, evaluated on the test months (Jun-Aug 2018: 18,603 delivered orders,
# 672 of them late).
#
# * **Pad the promise for the riskiest orders.** Adding 3 days to the riskiest 10% (by the blend scorer, chosen on
#   validation) avoids 82 late orders (12%) for 0.3 extra promise-days per order on average. That is 2.7 times what
#   padding random orders achieves, and three times as efficient per promise-day as padding everyone. In the test months
#   the slack rule would have rescued more (20%) and the pre-registered model far fewer (5%).
# * **Move the buffer instead of adding one.** Pad the riskiest 10% by 3 days and trim the safest 30% by 1 day. The
#   average promise does not change and late orders still fall by 11% (82 avoided, 8 created).
# * **Warn the customer.** If a warning recovers a quarter to half of the review gap, warning the riskiest 10% adds 5-10
#   stars per 1,000 orders, with no conversion risk but a real risk of worrying customers whose order arrives on time.
#
# **Value.** Padding the top 10% adds about 16 review stars per 1,000 orders, or 8 if only half the lateness penalty is
# really about the promise. Repeat purchases alone cannot justify it: it would break even only if a promised day cost less
# than 0.008% of conversion. Its case rests on the value of reviews, and its risk on conversion, which these data cannot
# measure.
#
# **Recommendation.** Run the budget-neutral reallocation as a customer-level randomised test on the riskiest 10%. The
# late-rate effect is detectable in about two months at 2018 volume and the review effect in about three, with checkout
# conversion as the guardrail.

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

import json
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


def fig_title(fig, title, subtitle=None):
    """Insight title and method subtitle for a multi-panel figure."""
    h = fig.get_figheight()
    fig.suptitle(title, x=0.01, y=1 - 0.04 / h, ha="left", va="top", fontsize=14, fontweight="bold", color=PALETTE["ink"])
    if subtitle:
        fig.text(0.01, 1 - 0.36 / h, subtitle, ha="left", va="top", fontsize=10, color="#5A6478")
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.50 if subtitle else 0.30) / h), pad=0.6)

# %% [markdown]
# ## 1. The scorer, rebuilt from notebook 02
#
# Notebook 02 ended with a drift-robust scorer: the average rank of the slack rule (promise minus the route's recent
# delivery time) and a logistic "mechanism" model trained on Jan 2017 - Mar 2018. Rebuild it and check that its
# test-period AUC matches notebook 02 before using it. The pre-registered logistic model is rebuilt too, for comparison.

# %%
M = json.load(open(METRICS, encoding="utf-8"))
m02, m01 = M["02_model"], M["01_eda"]
d = F.load(ROOT)
allf = F.build(d)
df = allf[allf["delivered"]].copy()
df["late"] = df["late"].astype(int)
tr, va, te = (df[df["period"] == p].copy() for p in ["train", "valid", "test"])
levels = F.category_levels(tr)
Xtr, Xte = F.model_frame(tr, levels), F.model_frame(te, levels)
CHOSEN = m02["pre_registered_choice"]
pre = (F.logistic_pipeline() if CHOSEN == "Logistic regression" else lgb.LGBMClassifier(**m02["best_params"])).fit(Xtr, tr["late"])
mech = F.logistic_pipeline(features=F.MECH_FEATURES).fit(Xtr[F.MECH_FEATURES], tr["late"])
te["p_pre"] = pre.predict_proba(Xte)[:, 1]
te["p"] = F.blend_score(te["slack_days"], mech.predict_proba(Xte[F.MECH_FEATURES])[:, 1])     # the score used for targeting
auc, auc_pre = roc_auc_score(te["late"], te["p"]), roc_auc_score(te["late"], te["p_pre"])
print(f"Blend: test AUC {auc:.4f} (notebook 02: {m02['test_final']['Blend (rule + mechanism)']['auc']:.4f}); "
      f"pre-registered {CHOSEN}: {auc_pre:.4f}; {len(te):,} test orders, {te['late'].mean():.2%} late")
assert abs(auc - m02["test_final"]["Blend (rule + mechanism)"]["auc"]) < 1e-3 and abs(auc_pre - m02["test"][CHOSEN]["auc"]) < 1e-3

# %% [markdown]
# ## 2. How a later promise changes a review
#
# The policy levers act on the **promise**, not on the delivery. Notebook 01 showed that customers grade the delivery
# against the promise: among orders that took the same number of days, late ones score 0.4-1.8 stars lower. So the value
# of moving an order's promise by *k* days is read off the relationship between review score and days late, estimated on
# the **training** period only:

# %%
smap_raw = tr.dropna(subset=["review_score"]).assign(dd=lambda x: x["delay_days"].clip(-30, 30)).groupby("dd")["review_score"].agg(["mean", "size"])
smap = smap_raw["mean"].reindex(range(-30, 31)).interpolate().rolling(3, center=True, min_periods=1).mean()


def stars(delay):
    return smap.reindex(np.clip(np.asarray(delay, float), -30, 30).round()).to_numpy()


on_time_score, late_score = stars([-10])[0], te.loc[te["late"] == 1, "delay_days"].pipe(stars).mean()
print(f"Expected score 10 days early {on_time_score:.2f}; on the day {stars([0])[0]:.2f}; 1 day late {stars([1])[0]:.2f}; "
      f"5 days late {stars([5])[0]:.2f}; test-period late orders on average {late_score:.2f}")
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.bar(smap_raw.index, smap_raw["mean"], color=[PALETTE["teal"] if i <= 0 else PALETTE["coral"] for i in smap_raw.index], alpha=0.35, width=0.85)
ax.plot(smap.index, smap.values, color=PALETTE["ink"], lw=2, label="Smoothed (3-day) mapping used below")
ax.axvline(0.5, color=PALETTE["grey"], ls="--", lw=1)
ax.set(xlabel="Delivered minus promised date, days (clipped at ±30)", ylabel="Average review score", ylim=(1, 5))
ax.legend(fontsize=9, loc="lower left")
headline(ax, "The review drops by about a star on the first day late, and keeps falling for a week",
         "Training period (Jan 2017 - Mar 2018), delivered orders with a review. Bars: raw mean per day; line: the mapping used by the policies.")
savefig(fig, "03-review-vs-delay", FIG); plt.show()

# %% [markdown]
# ## 3. Policy A: pad the promise for the riskiest orders
#
# Rule: add *k* days to the estimated delivery date shown at checkout for the riskiest *x%* of orders. Delivery itself
# does not change; an order that would have been *d* days late becomes *d − k* days late (on time if *d ≤ k*). The
# comparison is with two dumb alternatives at the same scale: padding **random** orders, and padding **every** order.
#
# The cost of padding is a longer promise, which may lose some customers at checkout. The data cannot measure that
# (it contains only completed orders), so it is expressed as **promise-days added** and priced under explicit assumptions
# in section 5.
#
# **Which score should pick the orders?** Padding by *k* days rescues only orders that would otherwise be late by *k* days
# or less. The best ranking for this action is therefore not necessarily the best overall risk ranking: it should find
# the near misses. The scorer is chosen on the **validation** months (share of late orders rescued by padding the top 10%
# by 3 days), and the test months are reported after the choice.

# %%
REC = {"share": 0.10, "k": 3}                       # the policy examined in detail below
rng = np.random.default_rng(SEED)
n, late_total = len(te), int(te["late"].sum())
base_stars = stars(te["delay_days"])
Xva = F.model_frame(va, levels)
va["p"] = F.blend_score(va["slack_days"], mech.predict_proba(Xva[F.MECH_FEATURES])[:, 1])
va["p_pre"] = pre.predict_proba(Xva)[:, 1]
SCORERS = {"Slack rule": lambda f: -f["slack_days"].to_numpy(), "Blend": lambda f: f["p"].to_numpy(),
           f"{CHOSEN} (pre-registered)": lambda f: f["p_pre"].to_numpy()}


def rescued(frame, score, share=REC["share"], k=REC["k"]):
    flag = np.zeros(len(frame))
    flag[np.argsort(-score)[: int(round(share * len(frame)))]] = 1
    d = frame["delay_days"].to_numpy()
    return ((d > 0) & (d - k * flag <= 0)).sum() / (d > 0).sum()


pick = pd.DataFrame({lab: {"validation (Apr-May)": rescued(va, sc(va)), "test (Jun-Aug)": rescued(te, sc(te))} for lab, sc in SCORERS.items()}).T
display(pick.style.format("{:.1%}").set_caption("Share of late orders rescued: top 10% padded by 3 days"))
PAD = pick["validation (Apr-May)"].idxmax()
order = np.argsort(-SCORERS[PAD](te))
print(f"Scorer for padding, chosen on validation: {PAD}")


def simulate(flag, k, alpha=1.0):
    """Effect of +k days on the flagged orders: late orders avoided, promise-days added and the expected review change
    (alpha = share of the lateness-review gap that a later promise actually recovers)."""
    new_delay = te["delay_days"].to_numpy() - k * flag
    gain = alpha * (stars(new_delay) - base_stars)
    return {"late avoided": late_total - int((new_delay > 0).sum()), "promise-days added": k * int(flag.sum()),
            "stars gained per 1,000 orders": np.nansum(gain) / n * 1000}


def top(share):
    f = np.zeros(n)
    f[order[: int(round(share * n))]] = 1
    return f


def top_by(score, share):
    f = np.zeros(n)
    f[np.argsort(-np.asarray(score))[: int(round(share * n))]] = 1
    return f


rows = []
for share in [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
    for k in [1, 2, 3, 5, 7]:
        r = simulate(top(share), k)
        rand = [simulate(rng.permutation(top(share)), k)["late avoided"] for _ in range(20)]
        rows.append({"share": share, "k": k, **r, "late avoided (random, mean of 20)": np.mean(rand)})
for k in [1, 2, 3, 5]:
    rows.append({"share": 1.0, "k": k, **simulate(np.ones(n), k), "late avoided (random, mean of 20)": np.nan})
pol = pd.DataFrame(rows)
alt_rows = []
for share in [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
    for lab, sc in SCORERS.items():
        if lab != PAD:
            alt_rows.append({"scorer": lab, "share": share, **simulate(top_by(sc(te), share), 3)})
alt = pd.DataFrame(alt_rows)
pol["% of late orders avoided"] = pol["late avoided"] / late_total
pol["avg extension, days per order"] = pol["promise-days added"] / n
pol["late avoided per 100 promise-days"] = pol["late avoided"] / pol["promise-days added"] * 100
pol["targeting vs random"] = pol["late avoided"] / pol["late avoided (random, mean of 20)"]
show = pol[(pol["k"] == 3) | (pol["share"] == 1.0)]
display(alt[alt["share"] == REC["share"]].assign(**{"% of late orders avoided": lambda d: d["late avoided"] / late_total}).set_index("scorer")
        .style.format({"% of late orders avoided": "{:.1%}", "stars gained per 1,000 orders": "{:.1f}"}).set_caption("Other scorers, top 10%, +3 days"))
display(show.style.format({"share": "{:.0%}", "% of late orders avoided": "{:.1%}", "avg extension, days per order": "{:.2f}",
                           "late avoided per 100 promise-days": "{:.1f}", "targeting vs random": "{:.1f}x", "stars gained per 1,000 orders": "{:.1f}",
                           "late avoided (random, mean of 20)": "{:.0f}"}, na_rep="-"))

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.35, 1]})
for k, c in [(1, PALETTE["light"]), (3, PALETTE["navy"]), (7, PALETTE["purple"])]:
    s_ = pol[(pol["k"] == k) & (pol["share"] < 1)].sort_values("share")
    a1.plot(s_["avg extension, days per order"], s_["% of late orders avoided"] * 100, marker="o", color=c if k != 1 else PALETTE["teal"],
            label=f"{PAD}-targeted, +{k} days")
s3 = pol[(pol["k"] == 3) & (pol["share"] < 1)].sort_values("share")
a1.plot(s3["avg extension, days per order"], s3["late avoided (random, mean of 20)"] / late_total * 100, marker="o", ls="--", color=PALETTE["grey"],
        label="Random orders, +3 days")
for lab, c in zip(alt["scorer"].unique(), [PALETTE["amber"], PALETTE["sage"]]):
    s_ = alt[alt["scorer"] == lab].sort_values("share")
    a1.plot(s_["promise-days added"] / n, s_["late avoided"] / late_total * 100, marker=".", ls=":", color=c, label=f"{lab}, +3 days")
bl = pol[pol["share"] == 1.0].sort_values("k")
a1.plot(bl["avg extension, days per order"], bl["% of late orders avoided"] * 100, marker="s", color=PALETTE["coral"], label="Every order, +1/2/3/5 days")
rec = pol[(pol["share"] == REC["share"]) & (pol["k"] == REC["k"])].iloc[0]
a1.scatter([rec["avg extension, days per order"]], [rec["% of late orders avoided"] * 100], s=160, facecolor="none", edgecolor=PALETTE["coral"], lw=2, zorder=5)
a1.annotate(f"top {REC['share']:.0%}, +{REC['k']} days:\n{rec['% of late orders avoided']:.0%} of late orders avoided",
            (rec["avg extension, days per order"], rec["% of late orders avoided"] * 100), xytext=(0.62, 1.5), textcoords="data", fontsize=9,
            arrowprops=dict(arrowstyle="-", color=PALETTE["grey"]))
a1.set(xlim=(0, 2.2), xlabel="Average promise extension, days per order (all orders)", ylabel="Late orders avoided, %", title="Late orders avoided vs promise added")
a1.legend(fontsize=8.5, loc="upper left")
eff_tab = pol[(pol["k"] == 3) & (pol["share"] < 1)].set_index("share")
a2.bar([f"{s:.0%}" for s in eff_tab.index], eff_tab["late avoided per 100 promise-days"], color=PALETTE["navy"], label=f"{PAD}-targeted")
a2.bar([f"{s:.0%}" for s in eff_tab.index], eff_tab["late avoided (random, mean of 20)"] / eff_tab["promise-days added"] * 100, color=PALETTE["grey"],
       width=0.4, label="Random")
a2.set(xlabel="Share of orders padded (+3 days)", ylabel="Late orders avoided per 100 promise-days", title="Efficiency of each promise-day")
a2.legend(fontsize=8.5)
fig_title(fig, f"Padding the riskiest {REC['share']:.0%} ({PAD.lower()}) by {REC['k']} days avoids {rec['% of late orders avoided']:.0%} of late orders for {rec['avg extension, days per order']:.1f} extra promise-days per order",
          "Test period Jun-Aug 2018, delivered orders. A padded order is late only if it was more than k days late. Dotted: other scorers, +3 days.")
savefig(fig, "03-policy-frontier", FIG); plt.show()

# %% [markdown]
# * **Targeting pays.** At every scale, the blend-targeted policy avoids 2.5-2.7 times as many late orders as padding
#   random orders. At +3 days it is three times as efficient per promise-day as padding everyone (1.5 against 0.5 late
#   orders avoided per 100 promise-days).
# * **Small buffers on more orders beat big buffers on few.** For the same 0.3 extra promise-days per order, +1 day on the
#   riskiest 30% avoids 15% of late orders, against 12% for +3 days on the riskiest 10%.
# * **The best scorer depends on the action.** Padding rescues only near misses. Validation preferred the blend (11.5% of
#   late orders rescued against 9.2% for the slack rule), but in the test months the slack rule rescued 20%, because it
#   ranks exactly the tight promises that the summer 2018 rule change produced. The pre-registered model would have
#   rescued 5%. A production version should track both scorers and switch on evidence.
# * **There is a cap.** Even padding half of all orders by 3 days avoids only 40% of late orders. Most late orders are late
#   by more than 3 days (median 7) and need faster delivery, not a different promise.
#
# ### A budget-neutral variant: move promise days from safe orders to risky ones
#
# Most orders arrive well before their promise (median slack about 12 days, notebook 01), so the safest orders can give
# up a day without becoming late. Pad the riskiest 10% by 3 days and trim the safest 30% by 1 day: the average promise
# does not change.

# %%
f_top, f_bottom = top(0.10), np.zeros(n)
f_bottom[order[-int(round(0.30 * n)):]] = 1
new_delay = te["delay_days"].to_numpy() - 3 * f_top + 1 * f_bottom
realloc = pd.Series({
    "net promise-days added": 3 * f_top.sum() - f_bottom.sum(),
    "late orders before": late_total, "late orders after": int((new_delay > 0).sum()),
    "late orders avoided (risky 10%)": int(((te["delay_days"].to_numpy() > 0) & (new_delay <= 0) & (f_top == 1)).sum()),
    "new late orders created (safe 30%)": int(((te["delay_days"].to_numpy() <= 0) & (new_delay > 0) & (f_bottom == 1)).sum()),
    "stars gained per 1,000 orders": np.nansum(stars(new_delay) - base_stars) / n * 1000})
display(realloc.to_frame("budget-neutral reallocation").style.format("{:,.1f}"))

# %% [markdown]
# The safest 30% give up a day of promise and only 8 of their orders (0.1%) turn late; the riskiest 10% gain 3 days and
# 82 late orders are avoided. Net: 74 fewer late orders (−11%) and about +17 stars per 1,000 orders, with no change in the
# average promise. The conversion risk is shared out rather than added, so this is the version to test first.

# %% [markdown]
# ## 4. Policy B: warn the customer (or nudge the seller) instead
#
# A proactive message ("your order may arrive a few days later than planned") does not change the promise, so it has no
# conversion cost, but its effect on reviews is unknown. Assume it recovers a share *β* of the review gap on orders that
# do turn out late, and costs *γ* stars on orders that arrive on time (a needless worry). Expected stars per 1,000 orders
# for the riskiest *x%*:

# %%
gap = stars([-5])[0] - base_stars                    # stars a late order loses vs a comfortably on-time one
gap = np.where(te["late"].to_numpy() == 1, gap, 0)
rows = []
for share in [0.05, 0.10, 0.20, 0.30]:
    f = top_by(te["p"].to_numpy(), share).astype(bool)          # warnings act on all late orders: rank by overall risk (blend)
    for beta in [0.25, 0.50]:
        for gamma in [0.0, 0.05]:
            val = beta * np.nansum(gap[f]) - gamma * int((f & (te["late"].to_numpy() == 0)).sum())
            rows.append({"share warned": share, "beta (gap recovered)": beta, "gamma (stars lost if on time)": gamma, "stars per 1,000 orders": val / n * 1000})
notify = pd.DataFrame(rows).pivot_table(index="share warned", columns=["beta (gap recovered)", "gamma (stars lost if on time)"], values="stars per 1,000 orders")
display(notify.style.format("{:+.1f}").format_index("{:.0%}", axis=0).format_index(lambda v: f"{v:.2f}", axis=1))

# %% [markdown]
# Warnings are cheap, but their value hangs on two unknowns.
# * **Best case.** If a warning recovers half the gap and worries nobody, warning the riskiest 20% adds about 15 stars per
#   1,000 orders, comparable to padding.
# * **If on-time customers lose even 0.05 stars,** the benefit at 20-30% coverage shrinks or turns negative. Most warned
#   orders arrive on time (precision in the top decile is about 12%), so warnings must be narrowly targeted.
#
# Nudging the seller to dispatch sooner has no such downside and is worth testing alongside.

# %% [markdown]
# ## 5. Sensitivity: when does padding pay?
#
# The unknown that decides policy A is the conversion cost of a longer promise. Express it as *c* = the relative drop in
# conversion per extra promised day for a padded order (if *c* = 1%, a +3-day promise loses 3% of the padded orders at
# checkout). What padding the riskiest 10% by 3 days buys and costs, per 1,000 orders, under a range of *c* and of *α*
# (the share of the lateness-review gap that a later promise truly recovers):

# %%
rep_gain = m01["repeat_180d_on_time"] - m01["repeat_180d_late"]           # repeat-purchase gap, notebook 01
rows = []
for alpha in [0.5, 0.75, 1.0]:
    r = simulate(top(REC["share"]), REC["k"], alpha=alpha)
    for c in [0.0, 0.0025, 0.005, 0.01, 0.02]:
        lost = r["promise-days added"] * c
        rows.append({"alpha": alpha, "c (conversion loss per promised day)": c, "late avoided per 1,000": r["late avoided"] / n * 1000,
                     "stars gained per 1,000": r["stars gained per 1,000 orders"], "repeat orders gained per 1,000": r["late avoided"] * alpha * rep_gain / n * 1000,
                     "orders lost at checkout per 1,000": lost / n * 1000})
sens = pd.DataFrame(rows)
display(sens.pivot_table(index="c (conversion loss per promised day)", columns="alpha",
                         values=["stars gained per 1,000", "repeat orders gained per 1,000", "orders lost at checkout per 1,000"]).style.format("{:.2f}")
        .format_index("{:.2%}", axis=0).format_index(lambda v: f"alpha {v:.2f}" if isinstance(v, float) else v, axis=1))
r_rec = simulate(top(REC["share"]), REC["k"])
breakeven_c = (r_rec["late avoided"] * rep_gain) / r_rec["promise-days added"]
print(f"Padding the top {REC['share']:.0%} by {REC['k']} days adds {r_rec['promise-days added']:,} promise-days and avoids {r_rec['late avoided']:,} late orders "
      f"(test period, {n:,} orders). Counting repeat purchases alone, it breaks even only if a promised day costs less than "
      f"{breakeven_c:.3%} of conversion; the case therefore rests on the value of reviews (seller reputation, ranking, word of mouth).")

# %%
fig, ax = plt.subplots(figsize=(10, 4.4))
cs = np.linspace(0, 0.02, 41)
for alpha, col in [(0.5, PALETTE["light"]), (0.75, PALETTE["teal"]), (1.0, PALETTE["navy"])]:
    r = simulate(top(REC["share"]), REC["k"], alpha=alpha)
    stars_per_lost = r["stars gained per 1,000 orders"] / (r["promise-days added"] * cs / n * 1000)
    ax.plot(cs * 100, np.where(cs > 0, stars_per_lost, np.nan), color=col if alpha != 0.5 else PALETTE["grey"], lw=2, label=f"alpha = {alpha:.2f}")
ax.set_yscale("log")
ax.set(xlabel="Conversion lost per promised day on a padded order, %", ylabel="Review stars gained per order lost (log scale)", xlim=(0, 2))
ax.legend(fontsize=9)
headline(ax, "The case for padding rests on how much a longer promise costs at checkout, which only an A/B test can measure",
         f"Policy: riskiest {REC['share']:.0%} of orders, +{REC['k']} days. Test period Jun-Aug 2018. Stars gained per order lost to a longer promise.")
savefig(fig, "03-sensitivity", FIG); plt.show()

# %% [markdown]
# Two numbers decide policy A:
# * **Benefit.** The share of the review penalty that a later promise truly recovers (alpha) scales the benefit linearly:
#   8-16 stars per 1,000 orders.
# * **Cost.** The conversion cost per promised day: at 1% per day the policy loses 3 orders per 1,000, about 5 review
#   stars gained per order lost at alpha = 1.
#
# Repeat purchases do not pay for padding at any realistic conversion cost (break-even 0.008% per day). The business case
# is reputation: the review score customers see on the seller and on the marketplace. Whether that is worth 3 orders per
# 1,000 is a judgement the A/B test should inform with real conversion data.

# %% [markdown]
# ## 6. The A/B test that would prove it
#
# **Design.** Score every order at checkout (the model uses checkout information only, so it can run before payment).
# Among orders in the riskiest 10%, randomise at the **customer** level (so a repeat customer sees one consistent promise):
# control = standard promise, treatment = promise + 3 days. Run for whole weeks; stratify by customer region, because the
# late rate varies so much by destination.
#
# * **Primary metric:** share of orders delivered after the promise shown (mechanical, fast to detect).
# * **Secondary:** average review score and the share of 1-2 star reviews.
# * **Guardrail:** checkout conversion of flagged sessions (needs session-level logging, which the public data lack).
# * **Also log:** delivery time itself (it should not change), cancellations, customer-service contacts.

# %%
power = NormalIndPower()
flag_rate = te["p"].rank(ascending=False, pct=True).le(REC["share"]).mean()
late_c = te.loc[top(REC["share"]) == 1, "late"].mean()
late_t = late_c - r_rec["late avoided"] / (top(REC["share"]) == 1).sum()
sd_score = te.loc[top(REC["share"]) == 1, "review_score"].std()
d_score = r_rec["stars gained per 1,000 orders"] / 1000 * n / (top(REC["share"]) == 1).sum()
monthly_orders = len(te) / 3
n_late = power.solve_power(effect_size=abs(proportion_effectsize(late_c, late_t)), alpha=0.05, power=0.8, ratio=1)
n_score = power.solve_power(effect_size=d_score / sd_score, alpha=0.05, power=0.8, ratio=1)
base_conv = 0.03                                         # illustrative checkout conversion; the public data have no sessions
n_conv = power.solve_power(effect_size=abs(proportion_effectsize(base_conv, base_conv * (1 - 0.05))), alpha=0.05, power=0.8, ratio=1)
plan = pd.DataFrame({
    "expected effect": [f"{late_c:.1%} -> {late_t:.1%} late", f"+{d_score:.2f} stars (SD {sd_score:.2f})", "detect a 5% relative drop from 3.0%"],
    "flagged orders (or sessions) per arm": [n_late, n_score, n_conv],
    "months at 2018 volume": [2 * n_late / (monthly_orders * REC["share"]), 2 * n_score / (monthly_orders * REC["share"]), np.nan]},
    index=["late rate (primary)", "review score (secondary)", "checkout conversion (guardrail, sessions)"])
display(plan.style.format({"flagged orders (or sessions) per arm": "{:,.0f}", "months at 2018 volume": "{:.1f}"}, na_rep="needs session data"))

# %% [markdown]
# Customers are randomised among the riskiest 10%.
# * **Primary metric** (11.6% to 7.2% late among flagged orders): about 680 flagged orders per arm, or 2.2 months at 2018 volume.
# * **Review effect** (+0.16 stars): about 890 per arm, or 2.9 months.
# * **Conversion guardrail:** the hard part. Detecting a 5% relative drop from 3% conversion needs about 200,000 sessions
#   per arm, which only session-level logging across the full checkout population can supply.
#
# Run the test for three months. Read the late rate early as a mechanical check, and decide on reviews and conversion together.

# %% [markdown]
# ## 7. Monitoring and retraining
#
# | What | How often | Trigger for review |
# |---|---|---|
# | AUC on matured labels (orders delivered or past their promise) | Weekly | Below 0.65 for two consecutive weeks |
# | Calibration: mean predicted vs observed late rate | Weekly | Ratio outside 0.7-1.4 (the level drifts; refit the Platt intercept) |
# | Score PSI and PSI of promised days, slack, distance | Weekly | Any above 0.25 |
# | Late rate inside the padded group vs the rest | Weekly | Padded group's late rate above the rest's (the buffer is too small) |
# | Changes to the promise algorithm itself | On release | Always: promised days is an input, so a new estimator means retraining |
# | Retrain | Monthly, on a rolling 12-15 months | Or immediately after any trigger |
#
# The two-month gap between training and use in notebook 02 is the operating model: labels mature 1-4 weeks after
# purchase, so the newest month of data is always incomplete.

# %%
report.update_metrics(str(METRICS), "03_policy", {
    "test_orders": n, "test_late_orders": late_total, "recommended": REC,
    "recommended_late_avoided_share": float(rec["% of late orders avoided"]), "recommended_avg_extension_days": float(rec["avg extension, days per order"]),
    "recommended_vs_random": float(rec["targeting vs random"]), "recommended_stars_per_1000": float(rec["stars gained per 1,000 orders"]),
    "blanket_3d_late_avoided_share": float(pol[(pol["share"] == 1.0) & (pol["k"] == 3)]["% of late orders avoided"].iloc[0]),
    "realloc": realloc.to_dict(), "repeat_gap": rep_gain, "breakeven_c_repeat_only": breakeven_c,
    "ab_n_per_arm": {"late_rate": n_late, "review_score": n_score, "conversion": n_conv},
})
print("metrics saved")

# %% [markdown]
# ## 8. Recommendation, limitations and next steps
#
# **Recommendation.** Do not ship a blanket longer promise.
# * Test the budget-neutral reallocation (+3 days for the riskiest 10%, −1 day for the safest 30%) for three months,
#   randomised at customer level. Primary metric: late rate. Secondary: review score. Guardrail: checkout conversion.
# * In parallel, test seller dispatch nudges for the riskiest orders; they carry no conversion risk.
# * Score with the blend, retrained monthly, and run the slack rule alongside as a shadow scorer.
#
# **Limitations**
# * Policy effects are simulated on completed orders. Delivery is assumed not to change when the promise does, and the
#   conversion effect is assumed, not measured.
# * The review mapping assumes customers grade against the promise. Notebook 01's same-speed comparison supports this,
#   but it is observational.
# * The test months include a change in the promise rules; a calmer period would give different numbers.
# * Money values need margins, commission and the value of a review star, which are not in the data.
#
# **What I would do next**
# * Build the test into checkout, with session logging for conversion.
# * Replace padding with a promise set from a predicted delivery-time distribution (a quantile of days to delivery per
#   route). That makes the buffer explicit and tunable per order.
# * Feed promise-rule changes into monitoring (section 7), so recalibration happens the week a change ships.
