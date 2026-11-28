"""Olist: data loading, the late-delivery label and purchase-time features, shared by the notebooks and the tests.

Loading reuses the ETL's own `load()` (etl/build_data.py), so the notebooks read exactly what the report reads.
Every feature is something the marketplace knows at the moment the customer pays: where the customer and seller are, what
was bought, the promised date shown at checkout, and the seller's track record **on orders already delivered before
this purchase**. Nothing that happens after checkout (approval, hand-over to the carrier, delivery, the review) is used.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

ETL_PATH = Path(__file__).resolve().parents[1] / "etl" / "build_data.py"
_spec = importlib.util.spec_from_file_location("olist_etl", ETL_PATH)
ETL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ETL)                       # definitions only; the ETL's main() is not run

START, END = ETL.START, ETL.END                     # analysis window: 2017-01-01 .. 2018-08-31 (complete months)
TS_COLS = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date",
           "order_estimated_delivery_date"]
BRAZIL_BOX = {"lat": (-34.0, 5.5), "lng": (-74.0, -34.0)}
REGION = {k: v[1] for k, v in ETL.STATES.items()}
SPLIT = {"train_end": pd.Timestamp("2018-04-01"), "valid_end": pd.Timestamp("2018-06-01"), "test_end": END}

NUM_FEATURES = ["distance_km", "same_state", "promised_days", "route_expected_days", "slack_days", "order_value", "freight_value", "freight_ratio",
                "weight_kg", "volume_l", "max_item_weight_kg", "n_items", "n_sellers", "n_products", "installments", "purchase_dow", "purchase_hour",
                "seller_late_rate", "seller_n_prior", "net_late_rate_30d", "cstate_late_rate_30d", "lat_customer", "lng_customer"]
CAT_FEATURES = ["customer_state", "seller_state", "route", "category_group", "payment_type"]
FEATURES = NUM_FEATURES + CAT_FEATURES
FEATURE_LABELS = {
    "distance_km": "Customer-seller distance (km)", "same_state": "Same state", "promised_days": "Promised days",
    "route_expected_days": "Route's recent delivery time (days)", "slack_days": "Promise slack vs route (days)",
    "order_value": "Order value (BRL)", "freight_value": "Freight (BRL)", "freight_ratio": "Freight / price", "weight_kg": "Weight (kg)",
    "volume_l": "Volume (litres)", "max_item_weight_kg": "Heaviest item (kg)", "n_items": "Items", "n_sellers": "Sellers",
    "n_products": "Distinct products", "installments": "Instalments", "purchase_month": "Purchase month", "purchase_dow": "Purchase weekday",
    "purchase_hour": "Purchase hour", "seller_late_rate": "Seller's past late rate", "seller_n_prior": "Seller's past deliveries",
    "net_late_rate_30d": "Network late rate, last 30 days", "cstate_late_rate_30d": "Customer-state late rate, last 30 days",
    "lat_customer": "Customer latitude", "lng_customer": "Customer longitude", "customer_state": "Customer state",
    "seller_state": "Seller state", "route": "Route", "category_group": "Category group", "payment_type": "Payment type",
}
# fields that exist in the source but are only known after checkout: never features (see notebook 01, leakage audit)
POST_PURCHASE_FIELDS = {
    "order_status": "the order's current state, i.e. the outcome so far",
    "order_approved_at": "payment approval, minutes to days after checkout",
    "order_delivered_carrier_date": "hand-over to the carrier, after checkout",
    "order_delivered_customer_date": "delivery: defines the label",
    "review_score / review_* ": "written after (or at) delivery",
}


# ------------------------------------------------------------------ loading
def find_raw(root: Path):
    """Folder that holds olist.zip (or the CSVs): $OLIST_RAW, then the usual local places. None -> the ETL downloads it."""
    root = Path(root)
    for c in [os.environ.get("OLIST_RAW"), root / ".raw", root / "etl" / ".raw", root.parent / "_raw"]:
        if c and ((Path(c) / "olist.zip").exists() or (Path(c) / "olist_orders_dataset.csv").exists()):
            return str(c)
    return None


def load(root: Path) -> dict:
    return ETL.load(find_raw(root))


def orders_frame(d: dict, window: bool = True) -> pd.DataFrame:
    """Orders with parsed timestamps, the unique customer and the customer's location fields."""
    o = d["orders"].copy()
    for c in TS_COLS:
        o[c] = pd.to_datetime(o[c])
    if window:
        o = o[(o["order_purchase_timestamp"] >= START) & (o["order_purchase_timestamp"] <= END)].copy()
    cust = d["customers"][["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_state"]]
    return o.merge(cust, on="customer_id", how="left")


def add_label(o: pd.DataFrame) -> pd.DataFrame:
    """The report's definition: an order is late when it was delivered on a later calendar day than the estimated date.
    Only orders with status 'delivered' and a delivery date get a label (others: label missing)."""
    o = o.copy()
    o["delivered"] = (o["order_status"] == "delivered") & o["order_delivered_customer_date"].notna()
    delay = (o["order_delivered_customer_date"].dt.normalize() - o["order_estimated_delivery_date"].dt.normalize()).dt.days
    o["delay_days"] = delay.where(o["delivered"])
    o["late"] = (o["delay_days"] > 0).astype(float).where(o["delivered"])
    o["delivery_days"] = ((o["order_delivered_customer_date"] - o["order_purchase_timestamp"]).dt.total_seconds() / 86400).where(o["delivered"])
    return o


# ------------------------------------------------------------------ geography
def zip_centroids(geo: pd.DataFrame) -> pd.DataFrame:
    """Median latitude/longitude per 5-digit zip prefix, after dropping points outside Brazil's bounding box.
    The source repeats each prefix many times (exact duplicates and nearby points); the median is robust to both."""
    g = geo[geo["geolocation_lat"].between(*BRAZIL_BOX["lat"]) & geo["geolocation_lng"].between(*BRAZIL_BOX["lng"])]
    return g.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].median().rename(
        columns={"geolocation_lat": "lat", "geolocation_lng": "lng"})


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance in km (mean Earth radius 6,371 km)."""
    lat1, lng1, lat2, lng2 = (np.radians(np.asarray(v, float)) for v in (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def route_type(customer_state: pd.Series, seller_state: pd.Series) -> pd.Series:
    cr, sr = customer_state.map(REGION), seller_state.map(REGION)
    return pd.Series(np.select([customer_state == seller_state, cr == sr], ["Same state", "Same region"], "Cross-region"),
                     index=customer_state.index).where(customer_state.notna() & seller_state.notna())


# ------------------------------------------------------------------ basket
def basket(d: dict) -> pd.DataFrame:
    """One row per order: size, value, freight, weight/volume and the primary seller (largest share of the item value)."""
    it = d["order_items"].merge(d["products"][["product_id", "product_category_name", "product_weight_g", "product_length_cm",
                                                "product_height_cm", "product_width_cm"]], on="product_id", how="left")
    tr = dict(zip(d["translation"]["product_category_name"], d["translation"]["product_category_name_english"]))
    it["cat_en"] = it["product_category_name"].map(tr).fillna(it["product_category_name"]).fillna("unknown")
    it["weight_kg"] = it["product_weight_g"] / 1000
    it["volume_l"] = it["product_length_cm"] * it["product_height_cm"] * it["product_width_cm"] / 1000
    agg = it.groupby("order_id").agg(n_items=("order_item_id", "size"), n_sellers=("seller_id", "nunique"), n_products=("product_id", "nunique"),
                                     order_value=("price", "sum"), freight_value=("freight_value", "sum"), weight_kg=("weight_kg", "sum"),
                                     volume_l=("volume_l", "sum"), max_item_weight_kg=("weight_kg", "max"))
    by_seller = it.groupby(["order_id", "seller_id"])["price"].sum().reset_index().sort_values(["order_id", "price"], ascending=[True, False])
    primary = by_seller.drop_duplicates("order_id").set_index("order_id")["seller_id"].rename("seller_id")
    top_item = it.sort_values(["order_id", "price"], ascending=[True, False]).drop_duplicates("order_id").set_index("order_id")["cat_en"]
    agg = agg.join(primary).join(top_item.map(ETL.category_group).rename("category_group"))
    agg["freight_ratio"] = agg["freight_value"] / agg["order_value"].where(agg["order_value"] > 0)
    return agg


# ------------------------------------------------------------------ time-aware history (no look-ahead)
def asof_sums(queries: pd.DataFrame, events: pd.DataFrame, value: str = "late", by: str | None = None,
              window_days: int | None = None) -> pd.DataFrame:
    """For each query (time column `t`, optional key `by`): the number of events and the sum of `value` over events whose
    `event_time` is strictly before t (and, with `window_days`, after t - window). Returns columns n, total, aligned with
    `queries`. This is the only way history enters a feature, so it is where look-ahead is ruled out (see the tests)."""
    def cum(ev):
        ev = ev.assign(event_time=ev["event_time"].astype("datetime64[ns]")).sort_values("event_time")
        g = ev.groupby(by) if by else ev.assign(_k=0).groupby("_k")
        ev["cum_n"] = g.cumcount() + 1
        ev["cum_total"] = g[value].cumsum()
        return ev[[c for c in [by, "event_time", "cum_n", "cum_total"] if c]]

    table = cum(events)

    def lookup(q_time):
        q = queries.assign(_t=q_time.astype("datetime64[ns]").to_numpy(), _row=np.arange(len(queries))).sort_values("_t")
        cols = ["_row", "_t"] + ([by] if by else [])
        m = pd.merge_asof(q[cols], table, left_on="_t", right_on="event_time", by=by, direction="backward", allow_exact_matches=False)
        return m.sort_values("_row")[["cum_n", "cum_total"]].fillna(0).to_numpy()

    upto = lookup(queries["t"])
    if window_days is not None:
        upto = upto - lookup(queries["t"] - pd.Timedelta(days=window_days) + pd.Timedelta(microseconds=1))
    return pd.DataFrame(upto, columns=["n", "total"], index=queries.index)


def _events(o: pd.DataFrame, cols) -> pd.DataFrame:
    ev = o.loc[o["delivered"].astype(bool), [*cols, "order_delivered_customer_date"]]
    return ev.rename(columns={"order_delivered_customer_date": "event_time"})


def seller_history(o: pd.DataFrame, m: float = 20.0, default_rate: float = 0.07) -> pd.DataFrame:
    """Seller's past late rate, smoothed towards the network's past late rate with `m` pseudo-orders:
    rate = (late_before + m * network_rate_before) / (n_before + m). Only orders **delivered strictly before** the purchase
    count, so the feature is known at checkout. `o` needs order_purchase_timestamp, seller_id, delivered,
    order_delivered_customer_date and late."""
    ev = _events(o, ["seller_id", "late"])
    q = pd.DataFrame({"t": o["order_purchase_timestamp"], "seller_id": o["seller_id"]}, index=o.index)
    s = asof_sums(q.dropna(subset=["seller_id"]), ev.dropna(subset=["seller_id"]), by="seller_id").reindex(o.index).fillna(0)
    net = asof_sums(q, ev)
    prior = (net["total"] / net["n"]).where(net["n"] > 0, default_rate)
    return pd.DataFrame({"seller_late_rate": (s["total"] + m * prior) / (s["n"] + m), "seller_n_prior": s["n"]}, index=o.index)


def recent_late_rates(o: pd.DataFrame, window_days: int = 30, min_n: int = 30) -> pd.DataFrame:
    """Late rate of deliveries completed in the `window_days` before the purchase: network-wide and for the customer's state
    (state falls back to the network when it has fewer than `min_n` recent deliveries). Tracks drift without look-ahead."""
    ev = _events(o, ["customer_state", "late"])
    q = pd.DataFrame({"t": o["order_purchase_timestamp"], "customer_state": o["customer_state"]}, index=o.index)
    net = asof_sums(q, ev, window_days=window_days)
    st = asof_sums(q, ev, by="customer_state", window_days=window_days)
    net_rate = (net["total"] / net["n"]).where(net["n"] > 0)
    st_rate = (st["total"] / st["n"]).where(st["n"] >= min_n, net_rate)
    return pd.DataFrame({"net_late_rate_30d": net_rate, "cstate_late_rate_30d": st_rate}, index=o.index)


def route_expected_days(o: pd.DataFrame, window_days: int = 60, min_n: int = 20) -> pd.DataFrame:
    """Expected delivery time for this route = mean delivery days of orders on the same route (customer state x seller state)
    delivered in the `window_days` before the purchase; falls back to the customer's state, then the network, when the route
    has fewer than `min_n` recent deliveries. `slack_days` = promised days - expected days: the buffer the promise really has.
    This encodes the mechanism of lateness (actual time > promise) in a form that survives changes to the promise rules."""
    o = o.assign(route_key=o["customer_state"].astype(str) + ">" + o["seller_state"].astype(str))
    ev = _events(o, ["route_key", "customer_state", "delivery_days"])
    q = pd.DataFrame({"t": o["order_purchase_timestamp"], "route_key": o["route_key"], "customer_state": o["customer_state"]}, index=o.index)
    r = asof_sums(q, ev, value="delivery_days", by="route_key", window_days=window_days)
    c = asof_sums(q, ev, value="delivery_days", by="customer_state", window_days=window_days)
    n = asof_sums(q, ev, value="delivery_days", window_days=window_days)
    net = n["total"] / n["n"].replace(0, np.nan)
    exp = (r["total"] / r["n"]).where(r["n"] >= min_n, (c["total"] / c["n"]).where(c["n"] >= min_n, net))
    promised = (o["order_estimated_delivery_date"] - o["order_purchase_timestamp"]).dt.total_seconds() / 86400
    return pd.DataFrame({"route_expected_days": exp, "slack_days": promised - exp, "route_n_recent": r["n"]}, index=o.index)


# ------------------------------------------------------------------ assembly
def build(d: dict) -> pd.DataFrame:
    """One row per order in the analysis window with the label (delivered orders) and every purchase-time feature.
    Seller history and recent rates use **all** delivered orders in the source (including 2016) as history."""
    allo = add_label(orders_frame(d, window=False))
    b = basket(d)
    allo = allo.join(b, on="order_id")
    sellers = d["sellers"].set_index("seller_id")
    allo["seller_zip"] = allo["seller_id"].map(sellers["seller_zip_code_prefix"])
    allo["seller_state"] = allo["seller_id"].map(sellers["seller_state"])
    allo = allo.join(seller_history(allo)).join(recent_late_rates(allo)).join(route_expected_days(allo))
    o = allo[(allo["order_purchase_timestamp"] >= START) & (allo["order_purchase_timestamp"] <= END)].copy()
    cen = zip_centroids(d["geolocation"])
    o["lat_customer"] = o["customer_zip_code_prefix"].map(cen["lat"])
    o["lng_customer"] = o["customer_zip_code_prefix"].map(cen["lng"])
    o["lat_seller"] = o["seller_zip"].map(cen["lat"])
    o["lng_seller"] = o["seller_zip"].map(cen["lng"])
    o["distance_km"] = haversine_km(o["lat_customer"], o["lng_customer"], o["lat_seller"], o["lng_seller"])
    o["same_state"] = (o["customer_state"] == o["seller_state"]).astype(int)
    o["route"] = route_type(o["customer_state"], o["seller_state"])
    o["promised_days"] = (o["order_estimated_delivery_date"] - o["order_purchase_timestamp"]).dt.total_seconds() / 86400
    pay = d["order_payments"]
    main_pay = pay.sort_values("payment_value", ascending=False).drop_duplicates("order_id").set_index("order_id")["payment_type"]
    o["payment_type"] = o["order_id"].map(main_pay).fillna("not_defined")
    o["installments"] = o["order_id"].map(pay.groupby("order_id")["payment_installments"].max())
    o["purchase_month"] = o["order_purchase_timestamp"].dt.month
    o["purchase_dow"] = o["order_purchase_timestamp"].dt.day_of_week
    o["purchase_hour"] = o["order_purchase_timestamp"].dt.hour
    o["period"] = np.select([o["order_purchase_timestamp"] < SPLIT["train_end"], o["order_purchase_timestamp"] < SPLIT["valid_end"]],
                            ["train", "valid"], "test")
    rev = d["order_reviews"].groupby("order_id")["review_score"].mean()
    o["review_score"] = o["order_id"].map(rev)
    return o.reset_index(drop=True)


# ------------------------------------------------------------------ model inputs (shared by notebooks 02 and 03)
SKEWED = ["distance_km", "order_value", "freight_value", "freight_ratio", "weight_kg", "volume_l", "max_item_weight_kg", "seller_n_prior",
          "route_expected_days", "n_items", "installments"]
LGBM_BASE = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=4)


def category_levels(train: pd.DataFrame) -> dict:
    """Category levels seen in the training period; anything new later becomes missing (no peeking at later levels)."""
    return {c: sorted(train[c].dropna().astype(str).unique()) for c in CAT_FEATURES}


def model_frame(df: pd.DataFrame, levels: dict) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CAT_FEATURES:
        values = X[c].astype(object)
        X[c] = pd.Categorical(values.where(values.isin(levels[c])), categories=levels[c])
    return X


def logistic_pipeline(C: float = 0.5, features=None):
    """Regularised logistic regression; every transform is fitted inside the pipeline, on the training fold only.
    `features` (optional) restricts the inputs, e.g. for an ablation."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
    use = set(features) if features is not None else set(FEATURES)
    skewed = [c for c in SKEWED if c in use]
    other = [c for c in NUM_FEATURES if c not in SKEWED and c in use]
    cats = [c for c in CAT_FEATURES if c in use]
    parts = []
    if skewed:
        log1p = FunctionTransformer(_log1p_clip, feature_names_out="one-to-one")
        parts.append(("log", Pipeline([("impute", SimpleImputer(strategy="median")), ("log1p", log1p), ("scale", StandardScaler())]), skewed))
    if other:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), other))
    if cats:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                                       ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200))]), cats))
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", LogisticRegression(C=C, max_iter=3000))])


def _log1p_clip(a):
    return np.log1p(np.clip(a, 0, None))


def linear_shap(pipe, X_background: pd.DataFrame, X: pd.DataFrame):
    """Exact SHAP values (log-odds) for the logistic pipeline: coefficient x (transformed value - background mean), with the
    one-hot columns of each categorical summed back into one value per original feature. Returns a shap.Explanation."""
    import shap
    prep, lr = pipe.named_steps["prep"], pipe.named_steps["model"]
    Zb, Z = prep.transform(X_background), prep.transform(X)
    Zb, Z = (np.asarray(z.todense()) if hasattr(z, "todense") else np.asarray(z) for z in (Zb, Z))
    contrib = (Z - Zb.mean(axis=0)) * lr.coef_[0]
    names = prep.get_feature_names_out()
    owner = []
    for nm in names:
        block, rest = nm.split("__", 1)
        owner.append(rest if block != "cat" else next(c for c in CAT_FEATURES if rest.startswith(c + "_")))
    feats = [f for f in X.columns if f in set(owner)]
    vals = np.column_stack([contrib[:, [i for i, o in enumerate(owner) if o == f]].sum(axis=1) for f in feats])
    data = np.column_stack([X[f].cat.codes.to_numpy(float) if isinstance(X[f].dtype, pd.CategoricalDtype) else X[f].to_numpy(float) for f in feats])
    base = float(lr.intercept_[0] + (Zb.mean(axis=0) * lr.coef_[0]).sum())
    return shap.Explanation(values=vals, base_values=np.full(len(X), base), data=data, feature_names=feats)


# ------------------------------------------------------------------ drift-robust scorer (notebook 02, section 7)
MECH_FEATURES = ["slack_days", "route_expected_days", "distance_km", "seller_late_rate", "seller_n_prior", "net_late_rate_30d",
                 "cstate_late_rate_30d", "freight_ratio", "weight_kg", "volume_l", "n_items", "n_sellers", "purchase_dow", "purchase_hour"]


def blend_score(slack_days, p_mech) -> np.ndarray:
    """Rank average of the slack rule (less slack = riskier) and the mechanism model's probability, as a 0-1 score.
    Ranks are taken within the scored batch, so the score orders orders; it is not a probability."""
    r1 = pd.Series(-np.asarray(slack_days, float)).rank(pct=True).to_numpy()
    r2 = pd.Series(np.asarray(p_mech, float)).rank(pct=True).to_numpy()
    return (r1 + r2) / 2
