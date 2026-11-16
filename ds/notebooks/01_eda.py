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
# # 01 · Late deliveries: what they cost, where they happen, what is known at checkout
#
# **Summary.** A late order costs two review stars: 4.29 on time against 2.27 late, which reproduces the published 4.3
# vs 2.3. Customers grade against the promise, not the speed: among orders that took the same time to arrive, late ones
# still score 0.4-1.8 stars lower. A late first order also lowers repeat purchase within 180 days from 1.80% to 1.23%.
#
# Of 99,092 orders in Jan 2017 - Aug 2018, 96,203 were delivered and get a label; 6.8% of those were late. Lateness is
# unstable, from 1.2% to 19.0% a month, because the promise (median 13-39 days from purchase) moved far more than delivery
# times (7-14 days). The late rate is 8.0% in the training months used in notebook 02, 5.5% in validation and 3.6% in test.
#
# Where lateness happens:
# * Distance and destination drive it: 4.4% under 50 km against 12.1% beyond 2,000 km, and 4-14% across the largest
#   customer states.
# * What is bought matters much less.
#
# The leakage audit classifies every field by when it becomes known. Post-checkout fields would "predict" lateness and
# are excluded. At checkout, the strongest single signal is the promise's slack against the route's recent delivery time
# (AUC 0.65, IV 0.30).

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


def fig_title(fig, title, subtitle=None):
    """Insight title and method subtitle for a multi-panel figure."""
    h = fig.get_figheight()
    fig.suptitle(title, x=0.01, y=1 - 0.04 / h, ha="left", va="top", fontsize=14, fontweight="bold", color=PALETTE["ink"])
    if subtitle:
        fig.text(0.01, 1 - 0.36 / h, subtitle, ha="left", va="top", fontsize=10, color="#5A6478")
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.50 if subtitle else 0.30) / h), pad=0.6)


PUBLISHED = {"review_on_time": 4.3, "review_late": 2.3}   # README: "A late order costs two review stars: 4.3 on time, 2.3 when late"

# %% [markdown]
# ## 1. Business understanding
#
# The report shows that a late order costs about two review stars. This project asks what the marketplace can do about it
# **before** the order is late: score every order at checkout for the risk of arriving after the date the customer was
# promised, then act on the riskiest ones.
#
# | Item | Decision |
# |---|---|
# | Decision served | At checkout: pad the promised date by *k* days for the riskiest orders, or warn the customer / nudge the seller |
# | Unit of analysis | Order (one customer checkout; 99% have a single seller) |
# | Target | Delivered on a later calendar day than the estimated delivery date shown at checkout (the report's `IsLate`) |
# | Population and window | Delivered orders purchased Jan 2017 - Aug 2018 (the report's analysis window) |
# | Information allowed | Only what exists when the customer pays: basket, locations, freight, the promise, the seller's past record |
# | Success metric | Ranking (ROC AUC, PR AUC) and calibration on later months; business value in review stars kept |
# | Money value | Review stars and repeat purchase (section 2); a longer promise may cost conversion (notebook 03) |
# | Constraints | The late rate drifts strongly over time; labels arrive only after delivery (weeks later); padding is visible to customers |

# %% [markdown]
# ## 2. Data audit
#
# The notebook loads the source with the ETL's own `load()` function, so it reads exactly what the report reads.

# %%
d = F.load(ROOT)
print({k: v.shape for k, v in d.items()})
o_all = F.add_label(F.orders_frame(d, window=False))
o = o_all[(o_all["order_purchase_timestamp"] >= F.START) & (o_all["order_purchase_timestamp"] <= F.END)].copy()
print(f"orders in the source: {len(o_all):,}; in the analysis window (Jan 2017 - Aug 2018): {len(o):,}")
display(audit.profile(o[["order_status", *F.TS_COLS, "customer_state"]]))
print("orders:", audit.duplicates(d["orders"], key=["order_id"]), "| items:", audit.duplicates(d["order_items"], key=["order_id", "order_item_id"]))
rv_per_order = d["order_reviews"].groupby("order_id").size()
print(f"reviews: {len(d['order_reviews']):,} rows, {(rv_per_order > 1).sum():,} orders with more than one review (averaged, as the ETL does)")

# %% [markdown]
# ### Order status and missing delivery dates

# %%
st = o.groupby("order_status").agg(orders=("order_id", "size"), missing_delivery_date=("order_delivered_customer_date", lambda s: s.isna().sum()))
st["share"] = st["orders"] / st["orders"].sum()
display(st.sort_values("orders", ascending=False).style.format({"orders": "{:,}", "missing_delivery_date": "{:,}", "share": "{:.2%}"}))
deliv_no_date = int(((o["order_status"] == "delivered") & o["order_delivered_customer_date"].isna()).sum())
print(f"'delivered' with no delivery date: {deliv_no_date} (dropped: no label). Modelling population: {int(o['delivered'].sum()):,} delivered orders.")
fig, ax = plt.subplots(figsize=(9, 2.8))
audit.plot_missing(o[F.TS_COLS], ax=ax, title="Missing timestamps follow the order status, not random loss")
plt.show()

# %% [markdown]
# 97% of orders in the window were delivered. Missing delivery dates belong to orders that never arrived (shipped,
# cancelled, unavailable, still processing), so they are not missing at random: they are a different outcome. They are
# excluded from the label, which slightly understates lateness: an order still "shipped" at the end of the data may well be
# late. The share of such orders is checked per month below to see whether that censoring matters.

# %% [markdown]
# ### Timestamps out of order and other impossible values

# %%
checks = pd.Series({
    "approved before purchase": int((o["order_approved_at"] < o["order_purchase_timestamp"]).sum()),
    "handed to carrier before purchase": int((o["order_delivered_carrier_date"] < o["order_purchase_timestamp"]).sum()),
    "handed to carrier before approval": int((o["order_delivered_carrier_date"] < o["order_approved_at"]).sum()),
    "delivered before carrier hand-over": int((o["order_delivered_customer_date"] < o["order_delivered_carrier_date"]).sum()),
    "delivered before purchase": int((o["order_delivered_customer_date"] < o["order_purchase_timestamp"]).sum()),
    "estimated date before purchase": int((o["order_estimated_delivery_date"] < o["order_purchase_timestamp"].dt.normalize()).sum()),
}, name="orders")
display(checks.to_frame())
promised = (o["order_estimated_delivery_date"] - o["order_purchase_timestamp"]).dt.total_seconds() / 86400
print(f"Promised days: median {promised.median():.1f}, P1 {promised.quantile(0.01):.1f}, P99 {promised.quantile(0.99):.1f}, max {promised.max():.0f}")

# %% [markdown]
# A few hundred carrier dates precede the purchase or the approval, and a handful of deliveries precede the carrier
# hand-over. These are recording errors in post-purchase fields that the model never uses, so they need no fix; they
# would matter only if carrier dates were used, and they are excluded anyway (leakage audit, section 6). The purchase and
# promise timestamps, which the model does use, are clean: no promise falls before its purchase.

# %% [markdown]
# ### Geolocation: duplicates per zip prefix

# %%
geo = d["geolocation"]
per_prefix = geo.groupby("geolocation_zip_code_prefix").size()
outside = ~(geo["geolocation_lat"].between(*F.BRAZIL_BOX["lat"]) & geo["geolocation_lng"].between(*F.BRAZIL_BOX["lng"]))
spread = geo[~outside].groupby("geolocation_zip_code_prefix")["geolocation_lat"].agg(lambda s: s.max() - s.min())
cen = F.zip_centroids(geo)
cust_cov = d["customers"]["customer_zip_code_prefix"].isin(cen.index).mean()
sell_cov = d["sellers"]["seller_zip_code_prefix"].isin(cen.index).mean()
print(f"{len(geo):,} geolocation rows for {geo['geolocation_zip_code_prefix'].nunique():,} zip prefixes: "
      f"{audit.duplicates(geo)['exact_duplicate_rows']:,} exact duplicate rows; rows per prefix median {per_prefix.median():.0f}, max {per_prefix.max():,}")
print(f"{outside.sum()} points fall outside Brazil's bounding box (dropped). Within a prefix the latitude range has median "
      f"{spread.median() * 111:.1f} km and P99 {spread.quantile(0.99) * 111:.0f} km.")
print(f"Prefixes with a centroid: customers {cust_cov:.1%}, sellers {sell_cov:.1%} (the rest get a missing distance, which the trees handle)")

# %% [markdown]
# The geolocation table is a list of points, not a lookup: each prefix appears 29 times on median, a quarter of the rows
# are exact duplicates, and a few points sit outside Brazil. One centroid per prefix (median of the points inside Brazil,
# as the ETL does for the map) gives a stable location at a resolution of a few kilometres, which is plenty for
# distances measured in hundreds of kilometres.

# %% [markdown]
# ## 3. The cost of a late order
#
# Reproduce the published fact first, then look at the shape behind it.

# %%
dl = o[o["delivered"]].copy()
rv = d["order_reviews"].groupby("order_id")["review_score"].mean()
dl["review_score"] = dl["order_id"].map(rv)
score = dl.groupby("late")["review_score"].agg(["mean", "count"])
print(f"Average review: on time {score.loc[0, 'mean']:.2f} ({score.loc[0, 'count']:,.0f} reviews), late {score.loc[1, 'mean']:.2f} "
      f"({score.loc[1, 'count']:,.0f}). Published: 4.3 and 2.3")
assert round(score.loc[0, "mean"], 1) == PUBLISHED["review_on_time"] and round(score.loc[1, "mean"], 1) == PUBLISHED["review_late"]
dl["delay_band"] = pd.cut(dl["delay_days"], [-1000, -15, -8, -1, 0, 3, 7, 14, 1000],
                          labels=["15+ early", "8-14 early", "1-7 early", "On the day", "1-3 late", "4-7 late", "8-14 late", "15+ late"])
by_delay = dl.groupby("delay_band", observed=True).agg(orders=("order_id", "size"), score=("review_score", "mean"),
                                                       one_star=("review_score", lambda s: (s <= 1.5).mean()))
display(by_delay.style.format({"orders": "{:,}", "score": "{:.2f}", "one_star": "{:.1%}"}))

# %% [markdown]
# Is it lateness or slowness? If customers punish slow deliveries regardless of the promise, padding the promise will not
# help. Compare orders that took the **same time** to arrive, split by whether they beat their promise:

# %%
dl["speed_band"] = pd.cut(dl["delivery_days"], [0, 7, 14, 21, 30, 200], labels=["0-7 days", "8-14 days", "15-21 days", "22-30 days", "31+ days"])
same_speed = dl.pivot_table(index="speed_band", columns="late", values="review_score", aggfunc=["mean", "size"], observed=True)
same_speed.columns = [f"{a}_{'late' if b == 1 else 'on_time'}" for a, b in same_speed.columns]
same_speed["gap"] = same_speed["mean_on_time"] - same_speed["mean_late"]
display(same_speed.style.format({"mean_on_time": "{:.2f}", "mean_late": "{:.2f}", "size_on_time": "{:,.0f}", "size_late": "{:,.0f}", "gap": "{:.2f}"}))

# %% [markdown]
# Within every delivery-time band, late orders score far below on-time orders that took just as long. The promise sets
# the expectation and the review grades against it. That is the premise behind padding the promise for risky orders
# (notebook 03); the gap shrinks somewhat for the slowest deliveries, where speed itself also hurts.
#
# ### Repeat purchase
#
# 97% of customers buy once, so the second cost is small in absolute terms but worth measuring. First orders before
# March 2018 (so that every customer has at least six months to come back), repeat = another order within 180 days of delivery:

# %%
oc = o_all.sort_values("order_purchase_timestamp")
oc["seq"] = oc.groupby("customer_unique_id").cumcount()
nxt = oc[oc["seq"] == 1].set_index("customer_unique_id")["order_purchase_timestamp"]
first = oc[(oc["seq"] == 0) & oc["delivered"] & (oc["order_purchase_timestamp"] >= F.START) & (oc["order_purchase_timestamp"] < "2018-03-01")].copy()
first["repeat_180d"] = ((first["customer_unique_id"].map(nxt) - first["order_delivered_customer_date"]).dt.days.between(0, 180)).astype(int)
first["first_order"] = np.where(first["late"] == 1, "Late", "On time")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
x = np.arange(len(by_delay))
a1.bar(x, by_delay["score"], color=[PALETTE["teal"] if i < 4 else PALETTE["coral"] for i in range(len(by_delay))])
for i, v in enumerate(by_delay["score"]):
    a1.text(i, v + 0.05, f"{v:.1f}", ha="center", fontsize=9)
a1.set_xticks(x, by_delay.index, rotation=0, fontsize=8.5)
a1.set(ylim=(1, 5), ylabel="Average review score (1-5)", xlabel="Delivered vs the promised date", title="Reviews by delay")
rep = eda.rate_by(first, "first_order", "repeat_180d", ax=a2, order=["On time", "Late"], rate_label="Repeat within 180 days",
                  title="Repeat purchase after the first order", subtitle=" ", xlabel="First order")
fig_title(fig, "A late order costs two review stars, and customers judge against the promise",
          "Delivered orders, Jan 2017 - Aug 2018. Right: first orders before Mar 2018, another order within 180 days of delivery (95% Wilson interval).")
savefig(fig, "01-cost-of-late", FIG); plt.show()
display(rep.style.format({"rows": "{:,}", "share": "{:.1%}", "rate": "{:.2%}", "ci_low": "{:.2%}", "ci_high": "{:.2%}"}))

# %% [markdown]
# Late first orders are followed by fewer repeat purchases: 1.23% (95% CI 0.92-1.64%) against 1.80% (1.69-1.92%), about
# a third fewer. The absolute effect is small because almost nobody comes back. In money terms the review (seller
# reputation, ranking, word of mouth) is the bigger cost; notebook 03 uses both.

# %% [markdown]
# ## 4. When are orders late? Strong drift over time

# %%
dl["month"] = dl["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
mon = dl.groupby("month").agg(orders=("order_id", "size"), late=("late", "sum"), promised=("order_estimated_delivery_date", "size"))
mon["rate"] = mon["late"] / mon["orders"]
mon["lo"], mon["hi"] = eda.wilson(mon["late"], mon["orders"])
mon["promised_days"] = dl.groupby("month").apply(lambda g: ((g["order_estimated_delivery_date"] - g["order_purchase_timestamp"]).dt.total_seconds() / 86400).median())
mon["actual_days"] = dl.groupby("month")["delivery_days"].median()
o["month"] = o["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
mon["in_transit_at_end"] = o.groupby("month")["order_status"].apply(lambda s: s.isin(["shipped", "invoiced", "processing", "approved", "created"]).mean())
display(mon[["orders", "rate", "promised_days", "actual_days", "in_transit_at_end"]].style.format(
    {"orders": "{:,}", "rate": "{:.1%}", "promised_days": "{:.1f}", "actual_days": "{:.1f}", "in_transit_at_end": "{:.1%}"}))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6))
a1.fill_between(mon.index, mon["lo"] * 100, mon["hi"] * 100, color=PALETTE["coral"], alpha=0.18, lw=0)
a1.plot(mon.index, mon["rate"] * 100, color=PALETTE["coral"], marker="o", ms=4)
for lab, (s, e), c in [("train", ("2017-01-01", "2018-03-31"), PALETTE["light"]), ("valid", ("2018-04-01", "2018-05-31"), PALETTE["amber"]),
                       ("test", ("2018-06-01", "2018-08-31"), PALETTE["teal"])]:
    a1.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=c, alpha=0.18, lw=0)
    a1.text(pd.Timestamp(s) + (pd.Timestamp(e) - pd.Timestamp(s)) / 2, 20.5, lab, ha="center", fontsize=9, color=PALETTE["ink"])
a1.set(ylabel="Late orders, % (95% Wilson interval)", title="Late rate by purchase month", ylim=(0, 22))
a2.plot(mon.index, mon["promised_days"], color=PALETTE["navy"], marker="o", ms=4, label="Promised (median)")
a2.plot(mon.index, mon["actual_days"], color=PALETTE["teal"], marker="o", ms=4, label="Actual (median)")
a2.fill_between(mon.index, mon["actual_days"], mon["promised_days"], color=PALETTE["light"], alpha=0.6, lw=0, label="Slack")
a2.set(ylabel="Days from purchase", title="Promised vs actual delivery time", ylim=(0, None))
a2.legend(fontsize=9)
fig_title(fig, "Lateness swings from 1% to 19% a month, because the promise tightened faster than delivery improved",
          "Delivered orders by purchase month. Shaded left: the out-of-time train / validation / test periods used in notebook 02.")
savefig(fig, "01-late-over-time", FIG); plt.show()

# %% [markdown]
# The late rate is anything but stable:
# * **Most of 2017:** 2.8-6.6%.
# * **Black Friday month (Nov 2017):** 12.4%.
# * **February-March 2018:** 14-19%. Delivery times rose to 13-14 days and the promise did not follow.
# * **June 2018:** 1.2%. The promise was lengthened (median 27 days) while delivery sped up (8 days).
# * **From July 2018:** the promise was cut sharply (13 days by August) and lateness climbed again.
#
# Lateness is the gap between two moving quantities, and one of them, the promise, is set by the marketplace itself.
# Two consequences for modelling: an out-of-time split is mandatory, and the model has to read the promise against how
# long deliveries currently take, not the promise alone. Orders still in transit at the end of the data are about 1% a
# month in 2018, so right-censoring barely biases the label.

# %% [markdown]
# ## 5. Where are orders late?

# %%
feat = F.build(d)
dlf = feat[feat["delivered"]].copy()
dlf["late"] = dlf["late"].astype(int)
fig, axes = plt.subplots(2, 2, figsize=(15, 9.4))
r_route = eda.rate_by(dlf, "route", "late", ax=axes[0, 0], order=["Same state", "Same region", "Cross-region"], rate_label="Late rate",
                      title="Route", subtitle=" ")
dlf["distance_band"] = eda.binned(dlf["distance_km"], bins=[0, 50, 200, 500, 1000, 2000, 5000],
                                  labels=["<50", "50-200", "200-500", "500-1,000", "1,000-2,000", "2,000+"])
r_dist = eda.rate_by(dlf, "distance_band", "late", ax=axes[0, 1], order=["<50", "50-200", "200-500", "500-1,000", "1,000-2,000", "2,000+", "Missing"],
                     rate_label="Late rate", title="Customer-seller distance, km", subtitle=" ")
top_states = dlf["customer_state"].value_counts().index[:14]
r_cs = eda.rate_by(dlf[dlf["customer_state"].isin(top_states)], "customer_state", "late", ax=axes[1, 0],
                   order=list(dlf[dlf["customer_state"].isin(top_states)].groupby("customer_state")["late"].mean().sort_values().index),
                   rate_label="Late rate", title="Customer state (14 largest)", subtitle=" ")
r_cat = eda.rate_by(dlf, "category_group", "late", ax=axes[1, 1], order=list(dlf.groupby("category_group")["late"].mean().sort_values().index),
                    rate_label="Late rate", title="Category group (main item)", subtitle=" ", rotate=30)
for ax in axes.flat:
    ax.set_xlabel("")
fig_title(fig, "Distance and destination drive lateness; what is bought matters much less",
          "Late rate per level with 95% Wilson interval (line) over the share of delivered orders (grey bars), Jan 2017 - Aug 2018.")
savefig(fig, "01-late-by-segment", FIG); plt.show()
display(pd.concat({"route": r_route, "distance": r_dist}).style.format({"rows": "{:,}", "share": "{:.1%}", "rate": "{:.1%}", "ci_low": "{:.1%}", "ci_high": "{:.1%}"}))

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
dlf["freight_band"] = eda.binned(dlf["freight_ratio"], q=5)
dlf["weight_band"] = eda.binned(dlf["weight_kg"], bins=[0, 0.5, 1, 2, 5, 10, 200], labels=["<0.5", "0.5-1", "1-2", "2-5", "5-10", "10+"])
r_fr = eda.rate_by(dlf, "freight_band", "late", ax=axes[0], rate_label="Late rate", title="Freight / price (quintiles)", subtitle=" ", rotate=20)
r_w = eda.rate_by(dlf, "weight_band", "late", ax=axes[1], order=["<0.5", "0.5-1", "1-2", "2-5", "5-10", "10+", "Missing"], rate_label="Late rate",
                  title="Basket weight, kg", subtitle=" ")
r_ss = eda.rate_by(dlf, "seller_state", "late", ax=axes[2], order=list(dlf["seller_state"].value_counts().index[:8]), rate_label="Late rate",
                   title="Seller state (8 largest)", subtitle=" ")
for ax in axes:
    ax.set_xlabel("")
fig_title(fig, "Freight share, weight and seller state add smaller, uneven signals",
          "Late rate with 95% Wilson interval; grey bars = share of delivered orders.")
plt.show()

# %% [markdown]
# * **Distance is the strongest geographic signal.** The late rate rises steadily from 4.4% under 50 km to 12.1% beyond
#   2,000 km.
# * **Route type is not monotone.** Same-state orders are late 4.5% of the time, but same-region orders (8.6%) are worse
#   than cross-region ones (7.7%).
# * **Destination matters.** The late rate runs from about 4% (Paraná, São Paulo, Minas Gerais) to 12-14% (Rio de Janeiro,
#   Bahia, Ceará).
# * **What is bought matters much less.** Category groups range from 5% to 7%; freight share, weight and seller state add
#   smaller, uneven signals.

# %% [markdown]
# ### Delivery time against the promise

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.4))
a1.hist(dlf["delay_days"].clip(-40, 30), bins=70, color=PALETTE["navy"], alpha=0.85)
a1.axvline(0.5, color=PALETTE["coral"], lw=1.2)
a1.text(1.5, a1.get_ylim()[1] * 0.9, f"late: {dlf['late'].mean():.1%}", color=PALETTE["coral"], fontsize=10)
a1.set(xlabel="Delivered minus promised date, days (clipped at -40 / +30)", ylabel="Orders", title="Most orders arrive well before the promise")
s = dlf.sample(15000, random_state=SEED)
a2.scatter(s["promised_days"].clip(upper=60), s["delivery_days"].clip(upper=60), s=3, alpha=0.25,
           c=np.where(s["late"] == 1, PALETTE["coral"], PALETTE["navy"]))
a2.plot([0, 60], [0, 60], ls="--", color=PALETTE["grey"], lw=1)
a2.set(xlabel="Promised days (clipped at 60)", ylabel="Actual days (clipped at 60)", title="Late orders sit above the diagonal")
fig_title(fig, f"The median order arrives {-dlf['delay_days'].median():.0f} days early: promises carry a large, uneven buffer",
          "Delivered orders, Jan 2017 - Aug 2018. Right: random sample of 15,000 orders; coral = late.")
plt.show()
print(f"Median slack (promised - actual): {(dlf['promised_days'] - dlf['delivery_days']).median():.1f} days; "
      f"late orders are late by a median of {dlf.loc[dlf['late'] == 1, 'delay_days'].median():.0f} days (P75 {dlf.loc[dlf['late'] == 1, 'delay_days'].quantile(0.75):.0f}).")

# %% [markdown]
# ## 6. Leakage audit: what is known at checkout?
#
# The model scores an order when the customer pays. Every field is classified by **when it becomes known**. The
# post-purchase ones are tested with `audit.leakage_screen` to show what they would do if they slipped in.

# %%
known = pd.DataFrame([
    ("order_purchase_timestamp, hour, weekday, month", "checkout", "feature"),
    ("order_estimated_delivery_date (the promise)", "checkout (shown to the customer)", "feature (promised days)"),
    ("customer / seller zip, state, region, distance", "checkout", "feature"),
    ("price, freight, items, sellers, product weight and size, category", "checkout", "feature"),
    ("payment type, instalments", "checkout", "feature"),
    ("seller's past late rate and volume", "checkout, from orders delivered before this purchase", "feature (time-aware)"),
    ("network / state late rate in the last 30 days", "checkout, from deliveries completed before this purchase", "feature (time-aware)"),
    ("order_approved_at", "minutes to days after checkout", "excluded"),
    ("order_delivered_carrier_date", "after checkout (seller hands over)", "excluded"),
    ("order_delivered_customer_date", "at delivery: defines the label", "excluded (label)"),
    ("order_status", "changes until delivery", "excluded"),
    ("review_score, review comments", "after (or at) delivery", "excluded (outcome)"),
], columns=["field", "known when", "use"]).set_index("field")
display(known)
cand = dlf.assign(
    approval_hours=(dlf["order_approved_at"] - dlf["order_purchase_timestamp"]).dt.total_seconds() / 3600,
    days_to_carrier=(dlf["order_delivered_carrier_date"] - dlf["order_purchase_timestamp"]).dt.total_seconds() / 86400,
    carrier_to_promise_days=(dlf["order_estimated_delivery_date"] - dlf["order_delivered_carrier_date"]).dt.total_seconds() / 86400,
    review=dlf["review_score"])
screen = audit.leakage_screen(cand, F.NUM_FEATURES + ["approval_hours", "days_to_carrier", "carrier_to_promise_days", "review"], "late", flag_at=0.75)
screen["known at checkout"] = np.where(screen.index.isin(F.NUM_FEATURES), "yes", "NO")
display(screen.style.format({"single_feature_auc": "{:.3f}"}))

# %% [markdown]
# Every post-checkout field is excluded by design, and the screen shows why that matters. The review (single-feature AUC
# 0.81) is flagged as leakage, and the hand-over to the carrier (0.65) would rank above almost every legitimate feature.
# Among checkout fields, the best single signals are the slack (0.65) and the route's recent delivery time (0.64);
# everything else is below 0.59. Approval time (0.54) is excluded too: it is known only minutes to days after checkout,
# and the score must exist when the promise is shown.

# %%
fig, ax = plt.subplots(figsize=(10, 6.2))
sc = screen.sort_values("single_feature_auc")
ax.barh([F.FEATURE_LABELS.get(i, i.replace("_", " ")) for i in sc.index], sc["single_feature_auc"],
        color=[PALETTE["coral"] if k == "NO" else PALETTE["teal"] for k in sc["known at checkout"]])
ax.axvline(0.5, color=PALETTE["grey"], lw=1)
ax.set_xlim(0.45, 1.0)
ax.set_xlabel("Single-feature ROC AUC (0.5 = no signal)")
headline(ax, "The review, written after delivery, would 'predict' lateness; at checkout, promise slack is the best single signal",
         "Coral: known only after checkout (excluded). Teal: known at checkout (features). Delivered orders, Jan 2017 - Aug 2018.")
savefig(fig, "01-leakage", FIG); plt.show()

# %% [markdown]
# ## 7. Feature relationships: correlation and information value

# %%
num = ["distance_km", "promised_days", "route_expected_days", "slack_days", "order_value", "freight_value", "freight_ratio", "weight_kg", "volume_l", "n_items",
       "installments", "seller_late_rate", "seller_n_prior", "net_late_rate_30d", "cstate_late_rate_30d"]
fig, ax = plt.subplots(figsize=(10, 8))
corr = eda.corr_heatmap(dlf, num, ax=ax, title="Size and freight move together; so do promise, slack, route time and distance")
plt.show()
display(eda.high_correlation_pairs(dlf, num, threshold=0.6))
iv = eda.iv_table(dlf, num + ["same_state"], "late", q=10)
display(iv.style.format({"iv": "{:.3f}"}))

# %% [markdown]
# * **Strong:** only the route's recent delivery time (IV 0.34) and the slack (0.30).
# * **Weak to medium:** the recent late rates, distance and same-state (0.08-0.11).
# * **Almost nothing on their own:** basket value, weight and size.
#
# Promise, slack, route time and distance are correlated by construction (slack = promise − route time, ρ 0.61-0.76), as
# are the size measures (weight and volume ρ 0.78, order value and freight share ρ −0.78). That matters for the logistic
# model, which is regularised, and for reading its coefficients; it does not matter for trees.

# %% [markdown]
# ## 8. What EDA changed in the plan
#
# * **Out-of-time validation only.** Leave a gap between training and use (labels arrive 1-4 weeks after purchase), and
#   report the drift rather than hide it.
# * **Model the mechanism.** Lateness means actual time > promise. Add the route's recent delivery time and the slack
#   (promise minus that time) as time-aware features. Keep raw promised days as a candidate, but check whether it still
#   works when the promise rules change.
# * **Time-aware history.** The seller's past late rate and the recent late rates are computed only from deliveries
#   completed before the purchase, and tested for look-ahead.
# * **Leave out purchase month.** With 20 months of data it would memorise one-off events, not learn a season.
# * **Treat the promise as the lever, valued in review stars and repeat purchases.** Padding the promise for risky orders
#   moves a review only if customers grade against the promise, which section 3 supports.

# %%
report.update_metrics(str(METRICS), "01_eda", {
    "orders_in_window": len(o), "delivered_orders": int(o["delivered"].sum()), "late_rate": float(dlf["late"].mean()),
    "review_on_time": float(score.loc[0, "mean"]), "review_late": float(score.loc[1, "mean"]),
    "repeat_180d_on_time": float(rep.loc["On time", "rate"]), "repeat_180d_late": float(rep.loc["Late", "rate"]),
    "late_rate_by_period": dlf.groupby("period")["late"].mean().to_dict(),
    "monthly_late_rate_min": float(mon["rate"].min()), "monthly_late_rate_max": float(mon["rate"].max()),
    "promised_days_median_first_month": float(mon["promised_days"].iloc[0]), "promised_days_median_last_month": float(mon["promised_days"].iloc[-1]),
    "leakage_flagged": list(screen.index[screen["review"] != ""]),
})
print("metrics saved")
