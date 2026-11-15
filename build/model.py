"""Semantic model definition for the Olist Marketplace report (writes TMDL)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "toolkit"))  # vendored copy of the shared design toolkit
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "_tools"))  # master copy, when present
from pbip import col, meas, m_table, calc_table, measure_table, calc_group, rel, write_model, csv_expressions  # noqa: E402

REPO = "powerbi-olist-marketplace"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NAME = "OlistMarketplace"
K = "KPI"  # measures table

DATE = '''VAR _start = DATE(2017, 1, 1)
VAR _end = DATE(2018, 8, 31)
RETURN
ADDCOLUMNS(
    CALENDAR(_start, _end),
    "Year", YEAR([Date]),
    "Quarter", "Q" & QUARTER([Date]),
    "Month Number", MONTH([Date]),
    "Month", FORMAT([Date], "MMM"),
    "Month Start", DATE(YEAR([Date]), MONTH([Date]), 1),
    "Year Month", FORMAT([Date], "MMM yy"),
    "Year Month Sort", YEAR([Date]) * 100 + MONTH([Date]),
    "Weekday", FORMAT([Date], "ddd"),
    "Weekday Number", WEEKDAY([Date], 2)
)'''

TABLES = [
    calc_table("Date", DATE, [
        col("Date", "dateTime", "dd mmm yyyy", key=True),
        col("Year", "int64", "0"), col("Quarter"), col("Month Number", "int64", "0", hidden=True),
        col("Month", sort="Month Number"), col("Month Start", "dateTime", "mmm yyyy"),
        col("Year Month", sort="Year Month Sort"), col("Year Month Sort", "int64", "0", hidden=True),
        col("Weekday", sort="Weekday Number"), col("Weekday Number", "int64", "0", hidden=True)],
        desc="Calendar for the analysis window (complete months, Jan 2017 - Aug 2018). Marked as the date table.", is_date=True),

    m_table("Customer", "dim_customer.csv", [
        col("CustomerKey", "int64", "0", hidden=True, key=True), col("City"), col("State"), col("StateName", desc="Brazilian state (full name)"),
        col("Region", desc="Brazilian macro-region"), col("Latitude", "double", cat="Latitude", hidden=True), col("Longitude", "double", cat="Longitude", hidden=True),
        col("FirstOrderDate", "dateTime", "dd mmm yyyy"), col("CohortMonth", "dateTime", "mmm yyyy", hidden=True),
        col("LifetimeOrders", "int64", "0", summarize="none"), col("CustomerType", desc="Repeat = 2+ orders in the window"),
        dict(col("Cohort", sort="Cohort Sort", desc="Month of the customer's first order"), computed=True),
        dict(col("Cohort Sort", "int64", "0", hidden=True), computed=True),
        dict(col("State Location", cat="Place", desc="StateName + country, for map geocoding"), computed=True)],
        desc="One row per unique customer (customer_unique_id).",
        extra_steps='''    Cohort = Table.AddColumn(Typed, "Cohort", each Date.ToText([CohortMonth], "MMM yyyy", "en-US"), type text),
    CohortSort = Table.AddColumn(Cohort, "Cohort Sort", each Date.Year([CohortMonth]) * 100 + Date.Month([CohortMonth]), Int64.Type),
    Result = Table.AddColumn(CohortSort, "State Location", each [StateName] & ", Brazil", type text)'''),

    m_table("Product", "dim_product.csv", [
        col("ProductKey", "int64", "0", hidden=True, key=True), col("Category"), col("CategoryGroup", desc="Category rolled up to 10 groups"),
        col("WeightKg", "double", "0.00"), col("VolumeLitres", "double", "0.0"), col("Photos", "int64", "0")],
        desc="Products sold in the window, with English category names."),

    m_table("Seller", "dim_seller.csv", [
        col("SellerKey", "int64", "0", hidden=True, key=True), col("City"), col("State"), col("StateName"), col("Region"),
        col("Latitude", "double", cat="Latitude", hidden=True), col("Longitude", "double", cat="Longitude", hidden=True),
        col("SellerDecile", "int64", "0", hidden=True), col("SellerDecileLabel", sort="SellerDecile", desc="GMV decile across the window; Top 10% = highest-selling sellers")],
        desc="Marketplace sellers."),

    m_table("Delivery Status", "dim_delivery_status.csv", [
        col("DeliveryStatus", sort="DeliveryStatusOrder", desc="Delivered date vs the date promised at checkout"),
        col("DeliveryStatusOrder", "int64", "0", hidden=True)], desc="Delivery outcome buckets."),

    m_table("Cohort Offset", "dim_cohort_offset.csv", [
        col("MonthsSinceFirst", "int64", "0", hidden=True), col("Month Label", sort="MonthsSinceFirst", desc="Months since the customer's first order")],
        desc="0-19 months after first purchase, for the retention matrix."),

    m_table("Orders", "fact_order.csv", [
        col("OrderKey", "int64", "0", hidden=True), col("CustomerKey", "int64", "0", hidden=True),
        col("PurchaseDate", "dateTime", "dd mmm yyyy", hidden=True), col("DeliveredDate", "dateTime", "dd mmm yyyy", hidden=True),
        col("EstimatedDate", "dateTime", "dd mmm yyyy", hidden=True), col("PurchaseHour", "int64", "0"), col("Status"),
        col("Items", "int64", "0", hidden=True), col("ItemsValue", "double", hidden=True), col("FreightValue", "double", hidden=True),
        col("PaymentValue", "double", hidden=True), col("PaymentType"), col("Installments", "int64", "0"),
        col("ReviewScore", "double", "0.0", hidden=True), col("DeliveryDays", "double", "0.0", hidden=True), col("DelayDays", "int64", "0", hidden=True),
        col("DeliveryStatus", hidden=True), col("IsLate", "int64", "0", hidden=True), col("IsDelivered", "int64", "0", hidden=True),
        col("CustomerOrderSeq", "int64", "0", hidden=True), col("MonthsSinceFirst", "int64", "0", hidden=True)],
        desc="Fact: one row per order (order-level delivery, payment and review)."),

    m_table("Order Lines", "fact_order_line.csv", [
        col("OrderKey", "int64", "0", hidden=True), col("LineNumber", "int64", "0", hidden=True), col("CustomerKey", "int64", "0", hidden=True),
        col("ProductKey", "int64", "0", hidden=True), col("SellerKey", "int64", "0", hidden=True), col("PurchaseDate", "dateTime", "dd mmm yyyy", hidden=True),
        col("Price", "double", hidden=True), col("Freight", "double", hidden=True), col("ReviewScore", "double", "0.0", hidden=True),
        col("IsLate", "int64", "0", hidden=True), col("IsDelivered", "int64", "0", hidden=True), col("DeliveryDays", "double", "0.0", hidden=True),
        col("DeliveryStatus", hidden=True)],
        desc="Fact: one row per order item. Order-level review and delivery status are copied onto the line grain for product/seller analysis."),
]

F_SALES, F_DEL, F_CUST, F_SELL, F_UI = "1 Sales", "2 Delivery & experience", "3 Customers & retention", "4 Sellers & categories", "9 Report UI"
CUR = "R$ #,0"
MEASURES = [
    meas("GMV", "SUM('Order Lines'[Price])", CUR, F_SALES, "Gross merchandise value: item prices, excluding freight."),
    meas("Freight", "SUM('Order Lines'[Freight])", CUR, F_SALES, "Freight charged to customers."),
    meas("Freight % of GMV", "DIVIDE([Freight], [GMV])", "0.0%", F_SALES, "Freight as a share of item value."),
    meas("Orders", "DISTINCTCOUNT('Order Lines'[OrderKey])", "#,0", F_SALES, "Orders with at least one item. Works with every dimension."),
    meas("AOV", "DIVIDE([GMV], [Orders])", CUR, F_SALES, "Average order value (GMV per order)."),
    meas("Order Count", "COUNTROWS('Orders')", "#,0", F_SALES, "Orders at order grain (responds to payment type and order attributes)."),
    meas("Items Sold", "COUNTROWS('Order Lines')", "#,0", F_SALES),
    meas("Customers", "DISTINCTCOUNT('Order Lines'[CustomerKey])", "#,0", F_SALES, "Unique buying customers."),
    meas("GMV PY", "CALCULATE([GMV], SAMEPERIODLASTYEAR('Date'[Date]))", CUR, F_SALES, "GMV in the same period last year."),
    meas("GMV YoY %", "PctChange([GMV], [GMV PY])", "+0.0%;-0.0%;0.0%", F_SALES, "Year-on-year GMV growth (uses the PctChange UDF)."),
    meas("Orders YoY %", "PctChange([Orders], CALCULATE([Orders], SAMEPERIODLASTYEAR('Date'[Date])))", "+0.0%;-0.0%;0.0%", F_SALES),
    meas("AOV YoY %", "PctChange([AOV], CALCULATE([AOV], SAMEPERIODLASTYEAR('Date'[Date])))", "+0.0%;-0.0%;0.0%", F_SALES),
    meas("Customers YoY %", "PctChange([Customers], CALCULATE([Customers], SAMEPERIODLASTYEAR('Date'[Date])))", "+0.0%;-0.0%;0.0%", F_SALES),

    meas("Delivered Orders", "CALCULATE(COUNTROWS('Orders'), 'Orders'[IsDelivered] = 1)", "#,0", F_DEL),
    meas("Late Orders", "CALCULATE(COUNTROWS('Orders'), 'Orders'[IsLate] = 1)", "#,0", F_DEL, "Delivered after the date promised at checkout."),
    meas("On-time Rate", "IF([Delivered Orders] > 0, 1 - DIVIDE([Late Orders], [Delivered Orders]))", "0.0%", F_DEL, "Share of delivered orders that arrived on or before the promised date."),
    meas("Late Rate", "DIVIDE([Late Orders], [Delivered Orders])", "0.0%", F_DEL),
    meas("Avg Delivery Days", "AVERAGE('Orders'[DeliveryDays])", "0.0", F_DEL, "Purchase to delivery, in days."),
    meas("Avg Review", "AVERAGE('Orders'[ReviewScore])", "0.00", F_DEL, "Average review score, 1-5 stars."),
    meas("Low Review Rate", "DIVIDE(CALCULATE(COUNTROWS('Orders'), 'Orders'[ReviewScore] <= 2), CALCULATE(COUNTROWS('Orders'), NOT ISBLANK('Orders'[ReviewScore])))",
         "0.0%", F_DEL, "Share of reviewed orders scored 1 or 2 stars."),
    meas("Avg Review On Time", "CALCULATE([Avg Review], 'Orders'[IsDelivered] = 1, 'Orders'[IsLate] = 0)", "0.00", F_DEL),
    meas("Avg Review Late", "CALCULATE([Avg Review], 'Orders'[IsLate] = 1)", "0.00", F_DEL),
    meas("Stars Lost When Late", "[Avg Review On Time] - [Avg Review Late]", "0.00", F_DEL, "Average review stars lost when an order arrives late."),
    meas("Seller On-time Rate", '''VAR _delivered = CALCULATE(DISTINCTCOUNT('Order Lines'[OrderKey]), 'Order Lines'[IsDelivered] = 1)
VAR _late = CALCULATE(DISTINCTCOUNT('Order Lines'[OrderKey]), 'Order Lines'[IsLate] = 1)
RETURN IF(_delivered > 0, 1 - DIVIDE(_late, _delivered))''', "0.0%", F_DEL, "On-time rate at line grain, so it responds to product and seller filters."),
    meas("Seller Avg Review", "AVERAGEX(VALUES('Order Lines'[OrderKey]), CALCULATE(MAX('Order Lines'[ReviewScore])))", "0.00", F_DEL,
         "Order-weighted review score at line grain (responds to product and seller filters)."),

    meas("New Customers", "CALCULATE(DISTINCTCOUNT('Orders'[CustomerKey]), 'Orders'[CustomerOrderSeq] = 1)", "#,0", F_CUST, "Customers placing their first order."),
    meas("Returning Customers", "CALCULATE(DISTINCTCOUNT('Orders'[CustomerKey]), 'Orders'[CustomerOrderSeq] > 1)", "#,0", F_CUST, "Customers placing a second or later order."),
    meas("Repeat Customer Rate", "DIVIDE(CALCULATE(DISTINCTCOUNT('Orders'[CustomerKey]), 'Customer'[CustomerType] = \"Repeat\"), DISTINCTCOUNT('Orders'[CustomerKey]))",
         "0.0%", F_CUST, "Share of customers with 2+ orders in the window."),
    meas("Revenue per Customer", "DIVIDE([GMV], [Customers])", CUR, F_CUST),
    meas("Cohort Size", "CALCULATE(DISTINCTCOUNT('Orders'[CustomerKey]), 'Orders'[MonthsSinceFirst] = 0, REMOVEFILTERS('Cohort Offset'))", "#,0", F_CUST,
         "Customers whose first order fell in the cohort month."),
    meas("Retention Rate", '''VAR _active = DISTINCTCOUNT('Orders'[CustomerKey])
RETURN IF(SELECTEDVALUE('Cohort Offset'[MonthsSinceFirst]) > 0, DIVIDE(_active, [Cohort Size]))''', "0.0%", F_CUST,
         "Share of a cohort ordering again N months after its first order (N > 0)."),

    meas("Active Sellers", "DISTINCTCOUNT('Order Lines'[SellerKey])", "#,0", F_SELL),
    meas("GMV per Seller", "DIVIDE([GMV], [Active Sellers])", CUR, F_SELL),
    meas("Top 10% Seller Share", "DIVIDE(CALCULATE([GMV], 'Seller'[SellerDecile] = 1), CALCULATE([GMV], REMOVEFILTERS('Seller')))", "0.0%", F_SELL,
         "Share of GMV generated by the top 10% of sellers (ranked on GMV across the window)."),
    meas("Category Share of GMV", "DIVIDE([GMV], CALCULATE([GMV], REMOVEFILTERS('Product')))", "0.0%", F_SELL),

    meas("GMV vs PY Label", "DeltaLabel([GMV YoY %], \"vs PY\")", None, F_UI, "Card caption, e.g. '+12.4% vs PY'."),
    meas("Orders vs PY Label", "DeltaLabel([Orders YoY %], \"vs PY\")", None, F_UI),
    meas("AOV vs PY Label", "DeltaLabel([AOV YoY %], \"vs PY\")", None, F_UI),
    meas("Customers vs PY Label", "DeltaLabel([Customers YoY %], \"vs PY\")", None, F_UI),
    meas("On-time vs PY Label", '''VAR _d = [On-time Rate] - CALCULATE([On-time Rate], SAMEPERIODLASTYEAR('Date'[Date]))
RETURN IF(ISBLANK(CALCULATE([On-time Rate], SAMEPERIODLASTYEAR('Date'[Date]))), BLANK(), FORMAT(_d * 100, "▲ 0.0;▼ 0.0;● 0.0") & " pts vs PY")''', None, F_UI),
    meas("Review vs PY Label", '''VAR _py = CALCULATE([Avg Review], SAMEPERIODLASTYEAR('Date'[Date]))
RETURN IF(ISBLANK(_py), BLANK(), FORMAT([Avg Review] - _py, "▲ 0.00;▼ 0.00;● 0.00") & " stars vs PY")''', None, F_UI),
    meas("Seller Share of GMV", "DIVIDE([GMV], CALCULATE([GMV], REMOVEFILTERS('Seller')))", "0.0%", F_SELL, "Share of total GMV for the sellers in context."),
    meas("Report Period", "FORMAT(MIN('Date'[Date]), \"mmm yyyy\") & \" - \" & FORMAT(MAX('Date'[Date]), \"mmm yyyy\")", None, F_UI),
]

RELS = [
    rel("Order Lines", "PurchaseDate", "Date", "Date"), rel("Order Lines", "CustomerKey", "Customer", "CustomerKey"),
    rel("Order Lines", "ProductKey", "Product", "ProductKey"), rel("Order Lines", "SellerKey", "Seller", "SellerKey"),
    rel("Order Lines", "DeliveryStatus", "Delivery Status", "DeliveryStatus"),
    rel("Orders", "PurchaseDate", "Date", "Date"), rel("Orders", "CustomerKey", "Customer", "CustomerKey"),
    rel("Orders", "DeliveryStatus", "Delivery Status", "DeliveryStatus"), rel("Orders", "MonthsSinceFirst", "Cohort Offset", "MonthsSinceFirst"),
]


FUNCTIONS = [
    dict(name="PctChange", desc="Relative change between two values; blank when the base is blank or zero.",
         body="""(newValue : NUMERIC, baseValue : NUMERIC) =>
IF(NOT ISBLANK(baseValue) && baseValue <> 0, DIVIDE(newValue - baseValue, baseValue))"""),
    dict(name="DeltaLabel", desc="Formats a relative change as a signed caption with an arrow, e.g. '▲ 12.4% vs PY'.",
         body="""(pct : NUMERIC, suffix : STRING) =>
IF(ISBLANK(pct), BLANK(), FORMAT(pct, "▲ 0.0%;▼ 0.0%;● 0.0%") & " " & suffix)"""),
]


def build(local=True):
    tc = calc_group("Time Comparison", [
        ("Current", "SELECTEDMEASURE()", None),
        ("PY", "CALCULATE(SELECTEDMEASURE(), SAMEPERIODLASTYEAR('Date'[Date]))", None),
        ("YoY", """VAR _cur = SELECTEDMEASURE()
VAR _py = CALCULATE(SELECTEDMEASURE(), SAMEPERIODLASTYEAR('Date'[Date]))
RETURN IF(NOT ISBLANK(_cur) && NOT ISBLANK(_py), _cur - _py)""", None),
        ("YoY %", "PctChange(SELECTEDMEASURE(), CALCULATE(SELECTEDMEASURE(), SAMEPERIODLASTYEAR('Date'[Date])))", '"+0.0%;-0.0%;0.0%"'),
        ("YTD", "TOTALYTD(SELECTEDMEASURE(), 'Date'[Date])", None),
        ("Rolling 3M", "CALCULATE(SELECTEDMEASURE(), DATESINPERIOD('Date'[Date], MAX('Date'[Date]), -3, MONTH))", None),
    ], desc="Time intelligence applied to any measure: current period, prior year, change and running views.")
    tables = TABLES + [measure_table(K, MEASURES, "All report measures, organised in display folders."), tc]
    exprs = csv_expressions(REPO, os.path.join(ROOT, "data") + "\\", default="Local" if local else "GitHub")
    write_model(os.path.join(ROOT, f"{NAME}.SemanticModel"), NAME, tables, RELS, exprs,
                desc="Olist Marketplace Performance: star schema over ~100k real Brazilian marketplace orders (Jan 2017 - Aug 2018).",
                functions=FUNCTIONS)


if __name__ == "__main__":
    build(local="--github" not in sys.argv)
    print("model written")
