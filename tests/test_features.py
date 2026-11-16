"""Project tests on tiny synthetic frames: label definition, geography and the no-look-ahead guarantee of the history features."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ds"))
import features as F  # noqa: E402

T = pd.Timestamp


def orders(rows):
    """rows: (seller, purchase, delivered or None, late or None, customer_state)."""
    o = pd.DataFrame(rows, columns=["seller_id", "order_purchase_timestamp", "order_delivered_customer_date", "late", "customer_state"])
    o["order_purchase_timestamp"] = pd.to_datetime(o["order_purchase_timestamp"], format="ISO8601")
    o["order_delivered_customer_date"] = pd.to_datetime(o["order_delivered_customer_date"], format="ISO8601")
    o["delivered"] = o["order_delivered_customer_date"].notna()
    return o


def test_late_label_uses_calendar_days_and_only_delivered_orders():
    o = pd.DataFrame({
        "order_status": ["delivered", "delivered", "delivered", "shipped", "delivered"],
        "order_purchase_timestamp": pd.to_datetime(["2018-01-01"] * 5),
        "order_estimated_delivery_date": pd.to_datetime(["2018-01-20"] * 5),
        "order_delivered_customer_date": pd.to_datetime(["2018-01-20 23:59", "2018-01-21 00:01", "2018-01-10", None, None], format="ISO8601"),
    })
    lab = F.add_label(o)
    assert lab["late"].tolist()[:3] == [0.0, 1.0, 0.0]                   # same day = on time; next calendar day = late
    assert lab["late"].iloc[3:].isna().all()                             # not delivered -> no label
    assert lab["delay_days"].tolist()[:3] == [0, 1, -10]


def test_seller_history_never_uses_outcomes_after_the_purchase():
    base = orders([
        ("s1", "2018-01-01", "2018-01-05", 1, "SP"),
        ("s1", "2018-01-02", "2018-01-20", 1, "SP"),     # delivered after the third order was placed
        ("s1", "2018-01-10", "2018-01-15", 0, "SP"),     # query: only the first order is history
        ("s1", "2018-01-25", "2018-01-30", 0, "SP"),     # query: three delivered orders are history
    ])
    h = F.seller_history(base, m=0)
    assert h.loc[2, "seller_n_prior"] == 1 and h.loc[2, "seller_late_rate"] == pytest.approx(1.0)
    assert h.loc[3, "seller_n_prior"] == 3 and h.loc[3, "seller_late_rate"] == pytest.approx(2 / 3)
    flipped = base.copy()
    flipped.loc[[1, 3], "late"] = 1 - flipped.loc[[1, 3], "late"]       # rewrite outcomes known only after order 2's purchase
    h2 = F.seller_history(flipped, m=0)
    assert h2.loc[2, "seller_late_rate"] == h.loc[2, "seller_late_rate"]
    assert h.loc[0, "seller_n_prior"] == 0                              # first order of a new seller: no history


def test_delivery_at_the_exact_purchase_instant_is_not_history():
    o = orders([("s1", "2018-01-01", "2018-01-05 10:00", 1, "SP"), ("s1", "2018-01-05 10:00", "2018-01-09", 0, "SP")])
    assert F.seller_history(o, m=0).loc[1, "seller_n_prior"] == 0


def test_smoothing_pulls_a_new_seller_towards_the_network_rate():
    rows = [(f"s{i}", "2018-01-01", "2018-01-03", int(i < 2), "SP") for i in range(10)]     # network: 20% late
    rows.append(("new", "2018-01-04", "2018-01-08", 1, "SP"))
    h = F.seller_history(orders(rows), m=20)
    assert h.iloc[-1]["seller_late_rate"] == pytest.approx(0.2)


def test_recent_rates_only_count_the_last_30_days_before_purchase():
    rows = [("s", "2017-12-01", "2018-01-01", 1, "SP"),          # 40 days before the query: outside the window
            ("s", "2018-01-20", "2018-01-25", 0, "SP"),
            ("s", "2018-01-21", "2018-02-05", 1, "RJ"),
            ("s", "2018-02-01", "2018-03-30", 1, "SP"),          # delivered after the query: never counted
            ("s", "2018-02-10", None, None, "SP")]               # the query
    r = F.recent_late_rates(orders(rows), window_days=30, min_n=1)
    assert r.iloc[-1]["net_late_rate_30d"] == pytest.approx(0.5)
    assert r.iloc[-1]["cstate_late_rate_30d"] == pytest.approx(0.0)


def test_haversine_matches_a_known_distance():
    sao_paulo, rio = (-23.5505, -46.6333), (-22.9068, -43.1729)
    assert F.haversine_km(*sao_paulo, *rio) == pytest.approx(361, abs=5)
    assert F.haversine_km(*sao_paulo, *sao_paulo) == pytest.approx(0)


def test_zip_centroids_ignore_points_outside_brazil_and_duplicates():
    geo = pd.DataFrame({"geolocation_zip_code_prefix": [1000] * 5,
                        "geolocation_lat": [-23.5, -23.5, -23.6, -23.5, 40.0],      # one point in the northern hemisphere
                        "geolocation_lng": [-46.6, -46.6, -46.7, -46.6, -3.0]})
    c = F.zip_centroids(geo)
    assert c.loc[1000, "lat"] == pytest.approx(-23.5) and c.loc[1000, "lng"] == pytest.approx(-46.6)


def test_route_type():
    cs, ss = pd.Series(["SP", "SP", "SP", None]), pd.Series(["SP", "RJ", "BA", "SP"])
    assert F.route_type(cs, ss).tolist()[:3] == ["Same state", "Same region", "Cross-region"]
    assert pd.isna(F.route_type(cs, ss).iloc[3])


def test_route_expectation_uses_recent_same_route_deliveries_and_falls_back():
    rows = []
    for i in range(25):                                                   # SP>SP route: 25 deliveries taking 4 days
        rows.append(("SP", "SP", f"2018-01-{1 + i % 20:02d}", 4.0))
    rows.append(("SP", "SP", "2018-01-26", 40.0))                         # delivered after the query: must be ignored
    rows.append(("RJ", "SP", "2018-01-10", 10.0))                         # thin route -> falls back to the RJ state / network
    o = pd.DataFrame(rows, columns=["customer_state", "seller_state", "order_purchase_timestamp", "delivery_days"])
    o["order_purchase_timestamp"] = pd.to_datetime(o["order_purchase_timestamp"]) - pd.Timedelta(days=5)
    o["order_delivered_customer_date"] = o["order_purchase_timestamp"] + pd.to_timedelta(o["delivery_days"], unit="D")
    o["delivered"] = True
    q = pd.DataFrame({"customer_state": ["SP", "RJ"], "seller_state": ["SP", "SP"], "delivery_days": [np.nan, np.nan], "delivered": False,
                      "order_purchase_timestamp": pd.to_datetime(["2018-01-25", "2018-01-25"]),
                      "order_delivered_customer_date": pd.NaT})
    allo = pd.concat([o, q], ignore_index=True)
    allo["order_estimated_delivery_date"] = allo["order_purchase_timestamp"] + pd.Timedelta(days=10)
    r = F.route_expected_days(allo, window_days=60, min_n=20)
    sp, rj = r.iloc[-2], r.iloc[-1]
    assert sp["route_expected_days"] == pytest.approx(4.0) and sp["slack_days"] == pytest.approx(6.0)
    assert rj["route_n_recent"] == 1 and rj["route_expected_days"] == pytest.approx((25 * 4 + 10) / 26)   # network fallback


def test_model_frame_turns_unseen_categories_into_missing_and_logistic_pipeline_fits():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({c: rng.uniform(0, 10, n) for c in F.NUM_FEATURES})
    for c in F.CAT_FEATURES:
        df[c] = rng.choice(["a", "b", "c"], n)
    df["late"] = (df["slack_days"] < 3).astype(int)
    levels = F.category_levels(df.iloc[:300])
    later = df.iloc[300:].copy()
    later.loc[later.index[0], "customer_state"] = "NEW"
    X = F.model_frame(later, levels)
    assert pd.isna(X["customer_state"].iloc[0]) and list(X.columns) == F.FEATURES
    pipe = F.logistic_pipeline().fit(F.model_frame(df.iloc[:300], levels), df["late"].iloc[:300])
    p = pipe.predict_proba(X)[:, 1]
    assert np.all((p >= 0) & (p <= 1)) and len(p) == 100


def test_linear_shap_is_exact_for_the_logistic_pipeline():
    rng = np.random.default_rng(1)
    n = 600
    df = pd.DataFrame({c: rng.uniform(0, 10, n) for c in F.NUM_FEATURES})
    for c in F.CAT_FEATURES:
        df[c] = rng.choice(["a", "b", "c"], n)
    y = (df["slack_days"] + rng.normal(0, 2, n) < 4).astype(int)
    levels = F.category_levels(df)
    X = F.model_frame(df, levels)
    pipe = F.logistic_pipeline().fit(X, y)
    e = F.linear_shap(pipe, X, X.iloc[:50])
    logit = pipe.decision_function(X.iloc[:50])
    assert np.allclose(e.values.sum(axis=1) + e.base_values, logit, atol=1e-8)       # SHAP values add up to the log-odds
    sub = F.logistic_pipeline(features=["slack_days", "customer_state"]).fit(X[["slack_days", "customer_state"]], y)
    assert sub.predict_proba(X[["slack_days", "customer_state"]]).shape == (n, 2)


def test_blend_score_orders_by_both_signals():
    s = F.blend_score([10, 0, 5], [0.1, 0.9, 0.5])          # second order: least slack and highest model risk
    assert s.argmax() == 1 and s.argmin() == 0 and np.all((s > 0) & (s <= 1))
