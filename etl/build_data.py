"""Build the star-schema CSVs for the Olist Marketplace Power BI model.

Source: Olist "Brazilian E-Commerce Public Dataset" (CC BY-NC-SA 4.0), ~100k real orders 2016-2018.
    https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Usage:  python etl/build_data.py [--raw <folder with olist zip or csvs>]
Output: data/*.csv  (UTF-8, comma-separated, ISO dates) — read by the semantic model.

Modelling decisions (also in README):
  * Two facts at different grains sharing conformed dimensions: FactOrder (one row per order) and
    FactOrderLine (one row per order item). Order-level attributes needed for product/seller analysis
    (review score, delivery status) are copied onto the line grain, so no fact-to-fact relationship is needed.
  * Analysis window = complete months only: 2017-01-01 .. 2018-08-31 (the edges of the dataset are partial).
  * Customer = customer_unique_id (Olist issues a new customer_id per order).
  * Cohort month = month of a customer's first purchase in the window; MonthsSinceFirst drives the retention matrix.
"""
import argparse, io, os, re, sys, urllib.request, zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data")
URL = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
START, END = pd.Timestamp("2017-01-01"), pd.Timestamp("2018-08-31 23:59:59")

STATES = {  # code: (name, region)
    "AC": ("Acre", "North"), "AL": ("Alagoas", "Northeast"), "AM": ("Amazonas", "North"), "AP": ("Amapá", "North"),
    "BA": ("Bahia", "Northeast"), "CE": ("Ceará", "Northeast"), "DF": ("Distrito Federal", "Central-West"),
    "ES": ("Espírito Santo", "Southeast"), "GO": ("Goiás", "Central-West"), "MA": ("Maranhão", "Northeast"),
    "MG": ("Minas Gerais", "Southeast"), "MS": ("Mato Grosso do Sul", "Central-West"), "MT": ("Mato Grosso", "Central-West"),
    "PA": ("Pará", "North"), "PB": ("Paraíba", "Northeast"), "PE": ("Pernambuco", "Northeast"), "PI": ("Piauí", "Northeast"),
    "PR": ("Paraná", "South"), "RJ": ("Rio de Janeiro", "Southeast"), "RN": ("Rio Grande do Norte", "Northeast"),
    "RO": ("Rondônia", "North"), "RR": ("Roraima", "North"), "RS": ("Rio Grande do Sul", "South"),
    "SC": ("Santa Catarina", "South"), "SE": ("Sergipe", "Northeast"), "SP": ("São Paulo", "Southeast"), "TO": ("Tocantins", "North"),
}

CATEGORY_GROUPS = [  # first match wins
    ("Home & Furniture", r"furniture|bed_bath|housewares|home|garden|kitchen|decor|la_cuisine|flowers|christmas|party|portable_kitchen|air_conditioning|construction|climate"),
    ("Health & Beauty", r"health|beauty|perfum|diapers|hygiene"),
    ("Electronics & Tech", r"computer|electronic|telephon|audio|tablets|consoles|games|pc_|dvds|cine_photo|signaling|security"),
    ("Sports & Leisure", r"sport|leisure|fitness|music|instruments|art|arts|cds"),
    ("Fashion & Accessories", r"fashio|watches|luggage|bags|shoes|underwear|clothes|jewel"),
    ("Toys & Baby", r"toys|baby"),
    ("Auto & Tools", r"auto|tools|industry|agro|market_place|stationery|office"),
    ("Books & Media", r"book|dvd|cds|media"),
    ("Food & Drinks", r"food|drink"),
    ("Pets", r"pet"),
]


def load(raw):
    def read(name):
        if raw and os.path.isdir(raw) and os.path.exists(os.path.join(raw, name)):
            return pd.read_csv(os.path.join(raw, name))
        zpath = os.path.join(raw, "olist.zip") if raw else None
        if not (zpath and os.path.exists(zpath)):
            os.makedirs(os.path.join(HERE, ".raw"), exist_ok=True)
            zpath = os.path.join(HERE, ".raw", "olist.zip")
            if not os.path.exists(zpath):
                print("downloading", URL)
                urllib.request.urlretrieve(URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            return pd.read_csv(io.BytesIO(z.read(name)))
    names = ["orders", "order_items", "order_payments", "order_reviews", "customers", "sellers", "products", "geolocation"]
    d = {n: read(f"olist_{n}_dataset.csv") for n in names}
    d["translation"] = read("product_category_name_translation.csv")
    return d


def category_group(cat):
    for g, rx in CATEGORY_GROUPS:
        if re.search(rx, cat or ""):
            return g
    return "Other"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", default=None); a = ap.parse_args()
    d = load(a.raw)
    os.makedirs(OUT, exist_ok=True)
    o = d["orders"].copy()
    for c in ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
              "order_delivered_customer_date", "order_estimated_delivery_date"]:
        o[c] = pd.to_datetime(o[c])
    o = o[(o.order_purchase_timestamp >= START) & (o.order_purchase_timestamp <= END)].copy()

    # --- customers (unique person) ---
    cust = d["customers"]
    o = o.merge(cust[["customer_id", "customer_unique_id"]], on="customer_id", how="left")
    geo = d["geolocation"].groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].median()
    first = cust.drop_duplicates("customer_unique_id")[["customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"]]
    ucust = sorted(o.customer_unique_id.unique())
    ckey = {u: i + 1 for i, u in enumerate(ucust)}
    dc = first[first.customer_unique_id.isin(ckey)].copy()
    dc["CustomerKey"] = dc.customer_unique_id.map(ckey)
    dc = dc.merge(geo, left_on="customer_zip_code_prefix", right_index=True, how="left")
    fo = o.groupby("customer_unique_id").order_purchase_timestamp.agg(["min", "count"])
    dc["FirstOrderDate"] = dc.customer_unique_id.map(fo["min"]).dt.date
    dc["CohortMonth"] = pd.to_datetime(dc["FirstOrderDate"]).dt.to_period("M").dt.to_timestamp().dt.date
    dc["LifetimeOrders"] = dc.customer_unique_id.map(fo["count"])
    dc["CustomerType"] = np.where(dc.LifetimeOrders > 1, "Repeat", "One-time")
    dc["StateName"] = dc.customer_state.map(lambda s: STATES[s][0])
    dc["Region"] = dc.customer_state.map(lambda s: STATES[s][1])
    dc["City"] = dc.customer_city.str.title()
    dim_customer = dc.rename(columns={"customer_state": "State", "geolocation_lat": "Latitude", "geolocation_lng": "Longitude"})[
        ["CustomerKey", "City", "State", "StateName", "Region", "Latitude", "Longitude", "FirstOrderDate", "CohortMonth", "LifetimeOrders", "CustomerType"]
    ].sort_values("CustomerKey")

    # --- order-level facts ---
    o["OrderKey"] = np.arange(1, len(o) + 1)
    o["CustomerKey"] = o.customer_unique_id.map(ckey)
    items = d["order_items"][d["order_items"].order_id.isin(o.order_id)].copy()
    agg_i = items.groupby("order_id").agg(Items=("order_item_id", "count"), ItemsValue=("price", "sum"), FreightValue=("freight_value", "sum"))
    pay = d["order_payments"][d["order_payments"].order_id.isin(o.order_id)]
    agg_p = pay.groupby("order_id").agg(PaymentValue=("payment_value", "sum"), Installments=("payment_installments", "max"))
    main_type = pay.sort_values("payment_value", ascending=False).drop_duplicates("order_id").set_index("order_id").payment_type
    rev = d["order_reviews"].groupby("order_id").review_score.mean()
    o = o.join(agg_i, on="order_id").join(agg_p, on="order_id")
    o["PaymentType"] = o.order_id.map(main_type).fillna("not_defined").str.replace("_", " ").str.title()
    o["ReviewScore"] = o.order_id.map(rev).round(2)
    delivered = o.order_delivered_customer_date.notna() & (o.order_status == "delivered")
    o["DeliveryDays"] = np.where(delivered, (o.order_delivered_customer_date - o.order_purchase_timestamp).dt.total_seconds() / 86400, np.nan).round(2)
    o["DelayDays"] = np.where(delivered, (o.order_delivered_customer_date.dt.normalize() - o.order_estimated_delivery_date.dt.normalize()).dt.days, np.nan)
    def bucket(row):
        if row.order_status != "delivered" or pd.isna(row.DelayDays):
            return ("Not delivered", 6)
        dd = row.DelayDays
        if dd < -7: return ("Early 7+ days", 1)
        if dd <= 0: return ("On time", 2)
        if dd <= 3: return ("Late 1-3 days", 3)
        if dd <= 7: return ("Late 4-7 days", 4)
        return ("Late 8+ days", 5)
    b = o.apply(bucket, axis=1, result_type="expand"); o["DeliveryStatus"], o["DeliveryStatusOrder"] = b[0], b[1]
    o["IsLate"] = ((o.DelayDays > 0) & delivered).astype(int)
    o["IsDelivered"] = delivered.astype(int)
    o = o.sort_values(["customer_unique_id", "order_purchase_timestamp"])
    o["CustomerOrderSeq"] = o.groupby("customer_unique_id").cumcount() + 1
    first_month = o.customer_unique_id.map(fo["min"]).dt.to_period("M")
    o["MonthsSinceFirst"] = (o.order_purchase_timestamp.dt.to_period("M") - first_month).apply(lambda x: x.n)
    o["Status"] = o.order_status.str.title()
    o["PurchaseDate"] = o.order_purchase_timestamp.dt.date
    o["DeliveredDate"] = o.order_delivered_customer_date.dt.date
    o["EstimatedDate"] = o.order_estimated_delivery_date.dt.date
    o["PurchaseHour"] = o.order_purchase_timestamp.dt.hour
    fact_order = o.sort_values("OrderKey")[[
        "OrderKey", "CustomerKey", "PurchaseDate", "DeliveredDate", "EstimatedDate", "PurchaseHour", "Status", "Items", "ItemsValue",
        "FreightValue", "PaymentValue", "PaymentType", "Installments", "ReviewScore", "DeliveryDays", "DelayDays",
        "DeliveryStatus", "DeliveryStatusOrder", "IsLate", "IsDelivered", "CustomerOrderSeq", "MonthsSinceFirst"]]

    # --- products & sellers ---
    tr = dict(zip(d["translation"].product_category_name, d["translation"].product_category_name_english))
    p = d["products"].copy()
    p["cat_en"] = p.product_category_name.map(tr).fillna(p.product_category_name).fillna("unknown")
    p = p[p.product_id.isin(items.product_id)].reset_index(drop=True)
    p["ProductKey"] = np.arange(1, len(p) + 1)
    p["Category"] = p.cat_en.str.replace("_", " ").str.replace(r"\s+\d+$", "", regex=True).str.strip().str.capitalize()
    p["CategoryGroup"] = p.cat_en.map(category_group)
    p["WeightKg"] = (p.product_weight_g / 1000).round(3)
    p["VolumeLitres"] = (p.product_length_cm * p.product_height_cm * p.product_width_cm / 1000).round(2)
    dim_product = p[["ProductKey", "Category", "CategoryGroup", "WeightKg", "VolumeLitres", "product_photos_qty"]].rename(columns={"product_photos_qty": "Photos"})
    pkey = dict(zip(p.product_id, p.ProductKey))
    s = d["sellers"][d["sellers"].seller_id.isin(items.seller_id)].reset_index(drop=True)
    s["SellerKey"] = np.arange(1, len(s) + 1)
    s = s.merge(geo, left_on="seller_zip_code_prefix", right_index=True, how="left")
    s["StateName"] = s.seller_state.map(lambda x: STATES[x][0]); s["Region"] = s.seller_state.map(lambda x: STATES[x][1])
    s["City"] = s.seller_city.str.title()
    skey = dict(zip(s.seller_id, s.SellerKey))
    # seller concentration: rank sellers by GMV in the window and bucket them into deciles (1 = top 10%)
    gmv = items.groupby("seller_id").price.sum()
    s["SellerGMV"] = s.seller_id.map(gmv).fillna(0)
    s["SellerDecile"] = (np.ceil(s.SellerGMV.rank(ascending=False, method="first") / len(s) * 10)).astype(int).clip(1, 10)
    s["SellerDecileLabel"] = s.SellerDecile.map(lambda d: "Top 10%" if d == 1 else f"{(d - 1) * 10}-{d * 10}%")
    dim_seller = s.rename(columns={"seller_state": "State", "geolocation_lat": "Latitude", "geolocation_lng": "Longitude"})[
        ["SellerKey", "City", "State", "StateName", "Region", "Latitude", "Longitude", "SellerDecile", "SellerDecileLabel"]]

    # --- line-level fact ---
    oi = items.merge(o[["order_id", "OrderKey", "CustomerKey", "PurchaseDate", "ReviewScore", "IsLate", "IsDelivered", "DeliveryDays", "DeliveryStatus"]], on="order_id")
    oi["ProductKey"] = oi.product_id.map(pkey); oi["SellerKey"] = oi.seller_id.map(skey)
    fact_line = oi.rename(columns={"order_item_id": "LineNumber", "price": "Price", "freight_value": "Freight"})[
        ["OrderKey", "LineNumber", "CustomerKey", "ProductKey", "SellerKey", "PurchaseDate", "Price", "Freight",
         "ReviewScore", "IsLate", "IsDelivered", "DeliveryDays", "DeliveryStatus"]].sort_values(["OrderKey", "LineNumber"])

    # --- small dimensions ---
    dim_delivery = (fact_order[["DeliveryStatus", "DeliveryStatusOrder"]].drop_duplicates().sort_values("DeliveryStatusOrder"))
    dim_cohort_offset = pd.DataFrame({"MonthsSinceFirst": range(0, 20)})
    dim_cohort_offset["Month Label"] = dim_cohort_offset.MonthsSinceFirst.map(lambda m: f"M{m}")

    for name, df in [("dim_customer", dim_customer), ("dim_product", dim_product), ("dim_seller", dim_seller),
                     ("dim_delivery_status", dim_delivery), ("dim_cohort_offset", dim_cohort_offset),
                     ("fact_order", fact_order.drop(columns=["DeliveryStatusOrder"])), ("fact_order_line", fact_line)]:
        df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False, encoding="utf-8", float_format="%.4f")
        print(f"{name:22s} {len(df):>8,d} rows")
    # quick facts for the README
    print("orders", len(fact_order), "| GMV", round(fact_order.ItemsValue.sum()), "| repeat customers",
          round((dim_customer.CustomerType == "Repeat").mean() * 100, 2), "% | on-time",
          round((1 - fact_order[fact_order.IsDelivered == 1].IsLate.mean()) * 100, 1), "%")


if __name__ == "__main__":
    main()
