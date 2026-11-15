"""Report definition (PBIR) for the Olist Marketplace Performance report."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "toolkit"))  # vendored copy of the shared design toolkit
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "_tools"))  # master copy, when present
from pbip import Report, write_pbip, C, M  # noqa: E402
from design import (W, MG, GUT, BODY_Y, NAVY, TEAL, GREY, RED, INK, MUTED, LIGHT, SOFT_RED, SOFT_TEAL, theme, chrome, kpi_band,  # noqa: E402
                    bar, combo, line, stacked_column, matrix, button_slicer, dropdown, in_filter, textbox, shape, azure_map, about_page)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NAME = "OlistMarketplace"
TITLE = "Olist Marketplace Performance"
SRC = "Olist Brazilian E-Commerce Public Dataset (CC BY-NC-SA 4.0), ~100K real orders, Jan 2017 - Aug 2018. Analysis and model: Mohamed Ayman."
K = lambda m: M("KPI", m)  # noqa: E731
YM = (C("Date", "Year Month"), "Month")


def slicers(p, year=None):
    button_slicer(p, "year", 1408, 92, 236, 76, C("Date", "Year"), "Year", selected=year)
    dropdown(p, "region", 1664, 92, 224, 76, C("Customer", "Region"), "Customer region")


def build():
    r = Report(os.path.join(ROOT, f"{NAME}.Report"), NAME, f"{NAME}.SemanticModel", theme())
    full = W - 2 * MG
    half = (full - GUT) // 2

    # ---------------------------------------------------------------- 1 Executive summary (defaults to 2018)
    p = r.page("exec", "Executive summary")
    chrome(p, TITLE, "GMV up 137% in 2018 on order volume, while on-time delivery slipped 4 points",
           "Jan-Aug 2018 vs Jan-Aug 2017  ·  R$7.4M GMV from 53.8K orders  ·  Order value flat (+0.1%)  ·  Home & Furniture is 31% of sales",
           "1 / 5", SRC)
    slicers(p, year=[2018])
    kpi_band(p, "kpi", [K("GMV"), K("Orders"), K("AOV"), K("Customers"), K("On-time Rate"), K("Avg Review")],
             deltas=[K("GMV vs PY Label"), K("Orders vs PY Label"), K("AOV vs PY Label"), K("Customers vs PY Label"),
                     K("On-time vs PY Label"), K("Review vs PY Label")])
    top_h, bot_h = 384, 688 - 384 - GUT
    combo(p, "trend", MG, BODY_Y, 1200, top_h, YM, [K("GMV")], [K("On-time Rate")],
          "Monthly GMV and on-time delivery", "Columns: GMV (R$)  ·  Line: share of delivered orders arriving on time", sort_cat=C("Date", "Year Month Sort"))
    bar(p, "cat", MG + 1200 + GUT, BODY_Y, full - 1200 - GUT, top_h, (C("Product", "CategoryGroup"), "Category group"), K("GMV"),
        "GMV by category group", "Ten groups rolled up from 70+ product categories", fmt_units=1000000)
    matrix(p, "tc", MG, BODY_Y + top_h + GUT, 900, bot_h, [(C("Product", "CategoryGroup"), "Category group")], [K("GMV")],
           "Growth by category: current vs prior year", "Calculation group 'Time Comparison' applied to GMV",
           columns=[(C("Time Comparison", "Time Comparison"), "Period")], sort=[(K("GMV"), "Descending")],
           filters=[in_filter("Time Comparison", "Time Comparison", ["Current", "PY", "YoY %"], "exec-tc")])
    azure_map(p, "map", MG + 900 + GUT, BODY_Y + top_h + GUT, full - 900 - GUT, bot_h, (C("Customer", "State Location"), "State"), K("GMV"),
              "Where GMV comes from", "Bubble size: GMV by customer state")

    # ---------------------------------------------------------------- 2 Delivery & experience
    p = r.page("delivery", "Delivery & experience")
    chrome(p, TITLE, "A late order costs two stars: reviews fall from 4.3 on time to 2.3 when late",
           "93.2% of orders arrive on time overall, but only 87% in the Northeast (Southeast: 94%)  ·  Promised date vs actual delivery", "2 / 5", SRC)
    slicers(p)
    kpi_band(p, "kpi", [K("On-time Rate"), K("Avg Delivery Days"), K("Late Orders"), K("Avg Review"), K("Stars Lost When Late"), K("Low Review Rate")])
    bar(p, "rev", MG, BODY_Y, half, 400, (C("Delivery Status", "DeliveryStatus"), "Delivery outcome"), (K("Avg Review"), "Avg review"),
        "Average review score by delivery outcome", "Stars (1-5)  ·  Bars shaded from red (low) to navy (high)", horizontal=False, sort_desc=False,
        gradient=(RED, NAVY), filters=[in_filter("Delivery Status", "DeliveryStatus", ["Early 7+ days", "On time", "Late 1-3 days", "Late 4-7 days", "Late 8+ days"], "d-rev")])
    line(p, "otr", MG + half + GUT, BODY_Y, half, 400, YM, [(K("On-time Rate"), "On-time rate")],
         "On-time rate and delivery time by month", "Teal: on-time rate  ·  Grey: average days from purchase to delivery",
         colors=(TEAL,), y2=[(K("Avg Delivery Days"), "Avg delivery days")], y2_colors=(GREY,), sort_cat=C("Date", "Year Month Sort"))
    matrix(p, "state", MG, BODY_Y + 400 + GUT, full, 264, [C("Customer", "Region"), (C("Customer", "StateName"), "State")],
           [K("Orders"), (K("Avg Delivery Days"), "Avg delivery days"), (K("On-time Rate"), "On-time rate"), (K("Avg Review"), "Avg review"),
            (K("Low Review Rate"), "1-2 star share")],
           "Delivery performance by customer region and state", "Expand a region for its states  ·  Red marks weak on-time rates and high low-review shares",
           gradients=[(K("On-time Rate"), SOFT_RED, "#FFFFFF"), (K("Low Review Rate"), "#FFFFFF", SOFT_RED)], databars=[K("Orders")],
           sort=[(K("On-time Rate"), "Ascending")])

    # ---------------------------------------------------------------- 3 Customers & retention
    p = r.page("customers", "Customers & retention")
    chrome(p, TITLE, "97% of customers buy only once; just 0.5% of each cohort returns the next month",
           "Growth is acquisition-led  ·  Retention is the largest untapped lever  ·  Cohort = month of first order", "3 / 5", SRC)
    slicers(p)
    kpi_band(p, "kpi", [K("Customers"), K("New Customers"), K("Returning Customers"), K("Repeat Customer Rate"), K("Revenue per Customer")])
    matrix(p, "cohort", MG, BODY_Y, 1100, 688, [C("Customer", "Cohort")], [(K("Retention Rate"), "Retention")],
           "Monthly cohort retention", "Share of each first-order cohort ordering again 1-12 months later  ·  darker = stronger retention",
           columns=[(C("Cohort Offset", "Month Label"), "Months after first order")], gradients=[(K("Retention Rate"), "#FFFFFF", TEAL)],
           filters=[in_filter("Cohort Offset", "Month Label", [f"M{k}" for k in range(1, 13)], "c-off")], font=9)
    rw = full - 1100 - GUT
    stacked_column(p, "newret", MG + 1100 + GUT, BODY_Y, rw, 332, YM, [(K("New Customers"), "New"), (K("Returning Customers"), "Returning")],
                   "New vs returning customers by month", "Returning customers barely register against acquisition", sort_cat=C("Date", "Year Month Sort"))
    bar(p, "pay", MG + 1100 + GUT, BODY_Y + 332 + GUT, rw, 332, (C("Orders", "PaymentType"), "Payment method"), (K("Order Count"), "Orders"),
        "Orders by payment method", "Credit card dominates; boleto (bank slip) is the second channel")

    # ---------------------------------------------------------------- 4 Sellers & categories
    p = r.page("sellers", "Sellers & categories")
    chrome(p, TITLE, "The top 10% of sellers generate 67% of GMV, a concentration risk worth managing",
           "3,068 active sellers  ·  R$4.4K average GMV per seller  ·  Freight adds 16.6% on top of item value", "4 / 5", SRC)
    slicers(p)
    kpi_band(p, "kpi", [K("Active Sellers"), K("GMV per Seller"), K("Top 10% Seller Share"), K("Freight % of GMV"), K("Seller On-time Rate")])
    bar(p, "decile", MG, BODY_Y, half, 400, (C("Seller", "SellerDecileLabel"), "Seller decile"), (K("Seller Share of GMV"), "Share of GMV"),
        "Share of GMV by seller decile", "Sellers ranked by GMV across the window, in groups of 10%", horizontal=False, sort_desc=False,
        sort_cat=C("Seller", "SellerDecile"))
    p.add("scatter", "scatterChart", MG + half + GUT, BODY_Y, half, 400,
          query={"Category": [{"field": C("Product", "CategoryGroup"), "queryRef": "Product.CategoryGroup", "nativeQueryRef": "Category group", "displayName": "Category group"}],
                 "X": [{"field": K("GMV"), "queryRef": "KPI.GMV", "nativeQueryRef": "GMV", "displayName": "GMV"}],
                 "Y": [{"field": K("Seller Avg Review"), "queryRef": "KPI.Seller Avg Review", "nativeQueryRef": "Avg review", "displayName": "Avg review"}],
                 "Size": [{"field": K("Orders"), "queryRef": "KPI.Orders", "nativeQueryRef": "Orders", "displayName": "Orders"}]},
          objects={"categoryLabels": [{"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}}}],
                   "dataPoint": [{"properties": {"fill": {"solid": {"color": {"expr": {"Literal": {"Value": f"'{NAVY}'"}}}}}}}]},
          vco={"title": [{"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "text": {"expr": {"Literal": {"Value": "'Category value vs customer satisfaction'"}}}}}],
               "subTitle": [{"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "text": {"expr": {"Literal": {"Value": "'X: GMV  ·  Y: average review  ·  Bubble: orders'"}}}}}]},
          alt="Scatter of category GMV against review score")
    matrix(p, "cats", MG, BODY_Y + 400 + GUT, full, 264, [(C("Product", "CategoryGroup"), "Category group"), C("Product", "Category")],
           [K("GMV"), (K("Category Share of GMV"), "Share of GMV"), K("AOV"), (K("Freight % of GMV"), "Freight % of GMV"),
            (K("Seller On-time Rate"), "On-time rate"), (K("Seller Avg Review"), "Avg review")],
           "Category scorecard", "Expand a group for its categories  ·  Data bars: share of GMV  ·  Review shaded red (weaker) to teal (stronger)",
           gradients=[(K("Seller Avg Review"), SOFT_RED, SOFT_TEAL, "#FFFFFF")], databars=[K("Category Share of GMV")], sort=[(K("GMV"), "Descending")])

    # ---------------------------------------------------------------- 5 About
    p = r.page("about", "About & method")
    chrome(p, TITLE, "How this report is built", "Questions, data, model and definitions behind every number", "5 / 5", SRC)
    about_page(p, [
        ("Business questions", ["Is the marketplace growing, and where does growth come from?", "How reliable is delivery, and what does lateness cost in satisfaction?",
                                "Do customers come back?", "How concentrated is the seller base?"]),
        ("Data", ["Olist Brazilian E-Commerce Public Dataset (Kaggle), CC BY-NC-SA 4.0.", "~100K real orders from 96K customers and 3K sellers.",
                  "Complete months only: Jan 2017 - Aug 2018.", "Python ETL builds the star schema; the model reads the CSVs straight from GitHub."]),
        ("Model & DAX", ["Star schema: two facts at different grains (Orders, Order Lines) sharing Date and Customer.",
                         "Calculation group 'Time Comparison': Current, PY, YoY, YoY %, YTD, Rolling 3M.",
                         "DAX user-defined functions: PctChange, DeltaLabel.", "Every measure documented, in display folders, in one KPI table."]),
    ], [("GMV", "item prices excluding freight."), ("On-time rate", "delivered on or before the date promised at checkout."),
        ("Repeat customer", "two or more orders in the window."), ("Retention rate (Mn)", "share of a first-order cohort ordering again n months later."),
        ("Seller decile", "sellers ranked by GMV across the window, in groups of 10%."), ("Customer", "customer_unique_id (Olist issues a new customer_id per order).")],
        "Built by Mohamed Ayman, Senior Data Scientist  ·  github.com/ayman-stat  ·  mohamedaymanstat.vercel.app")

    r.write()
    write_pbip(os.path.join(ROOT, f"{NAME}.pbip"), f"{NAME}.Report")


if __name__ == "__main__":
    build()
    print("report written")
