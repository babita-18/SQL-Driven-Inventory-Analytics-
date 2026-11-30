"""
StockSmart - Inventory Analytics Dashboard
Urban Retail Co. | 5 stores x 30 products x 730 days (2022-2023)

Run locally:   streamlit run dashboard/dashboard.py
Data files expected next to this script:
  - Inventory Snapshot.csv                      (SQL query 1 output)
  - Forecast Deviation.csv                      (SQL query 4 output)
  - ML MODEL/Forecast_Deviation_with_predictions.csv   (train.py output)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="StockSmart Inventory Dashboard", page_icon="📦", layout="wide")

BASE = Path(__file__).parent
SNAPSHOT_FILE = BASE / "Inventory Snapshot.csv"
FORECAST_FILE = BASE / "Forecast Deviation.csv"
PRED_FILE = BASE / "ML MODEL" / "Forecast_Deviation_with_predictions.csv"

FLAG_ORDER = ["Accurate", "Overforecasted", "Underforecasted"]
FLAG_COLORS = {"Accurate": "#2E7D32", "Overforecasted": "#C62828", "Underforecasted": "#1565C0"}


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.str.strip().str.lower()
    for col in ("store_id", "product_id"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    return df


@st.cache_data(show_spinner="Loading inventory data...")
def load_data() -> pd.DataFrame:
    snap = _clean(pd.read_csv(SNAPSHOT_FILE, encoding="utf-8-sig"))

    fc_path = PRED_FILE if PRED_FILE.exists() else FORECAST_FILE
    fc = _clean(pd.read_csv(fc_path, encoding="utf-8-sig"))
    fc = fc.rename(columns={"units_sold": "units_sold_fc"})
    keep = [c for c in fc.columns if c not in snap.columns or c in ("date", "store_id", "product_id")]

    df = snap.merge(fc[keep], on=["date", "store_id", "product_id"], how="left")
    df["units_sold_fc"] = df["units_sold_fc"].fillna(df["units_sold"])
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    return df


def turnover_table(df: pd.DataFrame) -> pd.DataFrame:
    """Inventory turnover = units sold in period / average inventory in period (per store-product)."""
    g = (
        df.groupby(["store_id", "product_id"])
        .agg(total_units_sold=("units_sold", "sum"),
             avg_inventory=("inventory_level", "mean"),
             avg_daily_sales=("units_sold", "mean"))
        .reset_index()
    )
    g["inventory_turnover"] = g["total_units_sold"] / g["avg_inventory"].replace(0, np.nan)
    g["days_of_supply"] = g["avg_inventory"] / g["avg_daily_sales"].replace(0, np.nan)
    return g.round({"avg_inventory": 1, "avg_daily_sales": 1, "inventory_turnover": 2, "days_of_supply": 2})


def low_stock_alerts(df_all: pd.DataFrame, alert_date: pd.Timestamp, window: int) -> pd.DataFrame:
    """Flag store-products whose stock on alert_date is below their trailing average daily sales.
    The window ends the day BEFORE alert_date, so no future data is used."""
    start = alert_date - pd.Timedelta(days=window)
    end = alert_date - pd.Timedelta(days=1)
    hist = df_all[(df_all["date"] >= start) & (df_all["date"] <= end)]
    avg = hist.groupby(["store_id", "product_id"])["units_sold"].mean().rename("avg_daily_sales").reset_index()
    today = df_all[df_all["date"] == alert_date][
        ["store_id", "product_id", "inventory_level", "units_sold", "units_ordered"]
    ]
    out = today.merge(avg, on=["store_id", "product_id"], how="inner")
    out["days_of_supply"] = out["inventory_level"] / out["avg_daily_sales"].replace(0, np.nan)
    out["shortfall_units"] = out["avg_daily_sales"] - out["inventory_level"]
    out = out[out["inventory_level"] < out["avg_daily_sales"]]
    return out.sort_values("days_of_supply").round(2)


def classify_forecast(df: pd.DataFrame, mode: str, tol: float) -> pd.Series:
    dev = df["units_sold_fc"] - df["demand_forecast"]
    band = tol if mode == "Units" else df["units_sold_fc"].abs() * tol / 100
    return np.select([dev > band, dev < -band], ["Underforecasted", "Overforecasted"], "Accurate")


def kpi(col, label, value, help_text=None):
    col.metric(label, value, help=help_text)


# ----------------------------------------------------------------------------
# Load + check
# ----------------------------------------------------------------------------
missing = [p.name for p in (SNAPSHOT_FILE,) if not p.exists()]
if missing or not (FORECAST_FILE.exists() or PRED_FILE.exists()):
    st.error(
        "Data files not found next to dashboard.py. Expected: 'Inventory Snapshot.csv' and "
        "'Forecast Deviation.csv' (or 'ML MODEL/Forecast_Deviation_with_predictions.csv')."
    )
    st.stop()

data = load_data()
min_d, max_d = data["date"].min().date(), data["date"].max().date()

# ----------------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------------
st.sidebar.title("📦 StockSmart")
st.sidebar.caption("Urban Retail Co. inventory analytics")

date_range = st.sidebar.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    d_start, d_end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    d_start, d_end = pd.Timestamp(min_d), pd.Timestamp(max_d)

stores = sorted(data["store_id"].unique())
products = sorted(data["product_id"].unique())
sel_stores = st.sidebar.multiselect("Stores", stores, default=stores)
sel_products = st.sidebar.multiselect("Products", products, default=products)

if not sel_stores or not sel_products:
    st.warning("Select at least one store and one product.")
    st.stop()

df = data[
    data["date"].between(d_start, d_end)
    & data["store_id"].isin(sel_stores)
    & data["product_id"].isin(sel_products)
]
if df.empty:
    st.warning("No data for these filters.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Showing **{len(df):,}** rows · {df['date'].min():%d %b %Y} – {df['date'].max():%d %b %Y}"
)

# ----------------------------------------------------------------------------
# Header + KPIs
# ----------------------------------------------------------------------------
st.title("Inventory Analytics Dashboard")
st.caption("SQL-driven inventory monitoring, turnover analysis and forecast accuracy for Urban Retail Co.")

turn = turnover_table(df)
alerts_end = low_stock_alerts(data[data["store_id"].isin(sel_stores) & data["product_id"].isin(sel_products)],
                              df["date"].max(), 7)
fc_df = df.dropna(subset=["demand_forecast"])
bias_pct = (fc_df["demand_forecast"].mean() / fc_df["units_sold_fc"].mean() - 1) * 100
mae = (fc_df["units_sold_fc"] - fc_df["demand_forecast"]).abs().mean()

c1, c2, c3, c4, c5, c6 = st.columns(6)
kpi(c1, "Units sold", f"{df['units_sold'].sum():,.0f}")
kpi(c2, "Avg inventory / SKU-day", f"{df['inventory_level'].mean():,.0f}")
kpi(c3, "Days of supply", f"{df['inventory_level'].mean() / df['units_sold'].mean():.2f}",
    "Average inventory ÷ average daily sales")
kpi(c4, "Avg turnover (period)", f"{turn['inventory_turnover'].mean():.1f}",
    "Units sold ÷ average inventory, per store-product, over the selected dates")
kpi(c5, "Low-stock alerts", f"{len(alerts_end)}",
    f"Store-products on {df['date'].max():%d %b %Y} with stock below their trailing 7-day average sales")
kpi(c6, "Forecast bias", f"{bias_pct:+.1f}%", "Average forecast vs average actual sales (positive = forecast too high)")

tabs = st.tabs(["📈 Overview", "🔄 Turnover", "🚨 Stock alerts", "🎯 Forecast accuracy", "🤖 ML model", "⬇️ Data"])

# ----------------------------------------------------------------------------
# 1. Overview
# ----------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Inventory vs sales over time")
    gran = st.radio("Granularity", ["Weekly", "Monthly"], horizontal=True, key="gran")
    rule = "W" if gran == "Weekly" else "MS"
    ts = (
        df.set_index("date")[["inventory_level", "units_sold", "units_ordered"]]
        .resample(rule).sum().reset_index()
        .melt(id_vars="date", var_name="metric", value_name="units")
    )
    ts["metric"] = ts["metric"].map({"inventory_level": "Inventory (sum of daily stock)",
                                     "units_sold": "Units sold", "units_ordered": "Units ordered"})
    fig = px.line(ts, x="date", y="units", color="metric", labels={"units": "Units", "date": ""})
    fig.update_layout(legend_title_text="", hovermode="x unified", height=380)
    st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.subheader("Units sold by store")
        by_store = df.groupby("store_id", as_index=False)["units_sold"].sum()
        fig = px.bar(by_store, x="store_id", y="units_sold", text_auto=".3s",
                     labels={"store_id": "Store", "units_sold": "Units sold"})
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        st.subheader("Average inventory by product")
        by_prod = (df.groupby("product_id", as_index=False)["inventory_level"].mean()
                   .sort_values("inventory_level", ascending=False))
        fig = px.bar(by_prod, x="product_id", y="inventory_level",
                     labels={"product_id": "Product", "inventory_level": "Avg inventory (units)"})
        fig.update_layout(height=340, xaxis_tickangle=-60)
        st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# 2. Turnover
# ----------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Inventory turnover by store-product")
    st.caption("Turnover = units sold in the selected period ÷ average inventory in that period. "
               "Compare products with each other: the value grows with the length of the period.")
    n = st.slider("Show top / bottom N", 5, 20, 10, key="topn")
    tsorted = turn.sort_values("inventory_turnover", ascending=False).copy()
    tsorted["label"] = tsorted["store_id"] + " · " + tsorted["product_id"]

    a, b = st.columns(2)
    with a:
        st.markdown(f"**Top {n}: fastest movers**")
        top = tsorted.head(n).sort_values("inventory_turnover")
        fig = px.bar(top, x="inventory_turnover", y="label", orientation="h", text_auto=".2f",
                     color_discrete_sequence=["#2E7D32"], labels={"inventory_turnover": "Turnover", "label": ""})
        fig.update_layout(height=30 * n + 80)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        st.markdown(f"**Bottom {n}: slowest movers**")
        bot = tsorted.tail(n).sort_values("inventory_turnover", ascending=False)
        fig = px.bar(bot, x="inventory_turnover", y="label", orientation="h", text_auto=".2f",
                     color_discrete_sequence=["#C62828"], labels={"inventory_turnover": "Turnover", "label": ""})
        fig.update_layout(height=30 * n + 80)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Turnover heatmap (product × store)**")
    heat = turn.pivot(index="product_id", columns="store_id", values="inventory_turnover")
    heat = heat.loc[heat.mean(axis=1).sort_values(ascending=False).index]
    fig = px.imshow(heat, aspect="auto", color_continuous_scale="Greens", text_auto=".1f",
                    labels={"color": "Turnover", "x": "Store", "y": "Product"})
    fig.update_layout(height=max(400, 22 * len(heat)))
    st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.markdown("**Average turnover by product (all selected stores)**")
        prod_avg = turn.groupby("product_id", as_index=False)["inventory_turnover"].mean().sort_values(
            "inventory_turnover", ascending=False)
        st.dataframe(prod_avg.round(2), hide_index=True, use_container_width=True, height=300)
    with b:
        st.markdown("**Average turnover by store**")
        store_avg = turn.groupby("store_id", as_index=False)["inventory_turnover"].mean().sort_values(
            "inventory_turnover", ascending=False)
        st.dataframe(store_avg.round(2), hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------------
# 3. Stock alerts
# ----------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Low-stock alerts")
    st.caption("A store-product is flagged when its stock on the alert date is below its average daily "
               "sales over the previous N days (the window ends the day before, so no future data is used).")
    a, b = st.columns(2)
    alert_day = a.date_input("Alert date", value=df["date"].max().date(),
                             min_value=(data["date"].min() + pd.Timedelta(days=1)).date(), max_value=max_d,
                             key="alert_day")
    window = b.slider("Look-back window (days)", 3, 30, 7, key="window")
    scope = data[data["store_id"].isin(sel_stores) & data["product_id"].isin(sel_products)]
    alerts = low_stock_alerts(scope, pd.Timestamp(alert_day), window)

    if alerts.empty:
        st.success(f"No low-stock alerts on {alert_day:%d %b %Y}.")
    else:
        st.error(f"{len(alerts)} store-products below one day of stock on {alert_day:%d %b %Y}")
        alerts["label"] = alerts["store_id"] + " · " + alerts["product_id"]
        fig = go.Figure()
        fig.add_bar(y=alerts["label"], x=alerts["inventory_level"], name="Stock on hand", orientation="h",
                    marker_color="#C62828")
        fig.add_bar(y=alerts["label"], x=alerts["avg_daily_sales"], name=f"Avg daily sales ({window}d)",
                    orientation="h", marker_color="#90A4AE")
        fig.update_layout(barmode="group", height=30 * len(alerts) + 120, xaxis_title="Units",
                          yaxis={"autorange": "reversed"})
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(alerts.drop(columns="label"), hide_index=True, use_container_width=True)

    st.markdown("---")
    st.subheader("Overstock watch")
    st.caption("Days of supply = average inventory ÷ average daily sales over the selected dates.")
    dos_threshold = st.slider("Flag as overstocked above (days of supply)", 1.0, 30.0, 3.0, 0.5, key="dos")
    over = turn[turn["days_of_supply"] > dos_threshold].sort_values("days_of_supply", ascending=False)
    st.write(f"**{len(over)}** store-products above {dos_threshold:g} days of supply "
             f"(dataset average: {turn['days_of_supply'].mean():.2f} days).")
    fig = px.histogram(turn, x="days_of_supply", nbins=30, labels={"days_of_supply": "Days of supply"})
    fig.add_vline(x=dos_threshold, line_dash="dash", line_color="#C62828")
    fig.update_layout(height=300, yaxis_title="Store-products")
    st.plotly_chart(fig, use_container_width=True)
    if not over.empty:
        st.dataframe(over, hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------------
# 4. Forecast accuracy
# ----------------------------------------------------------------------------
with tabs[3]:
    st.subheader("How accurate is the demand forecast?")
    a, b = st.columns(2)
    mode = a.radio("Tolerance type", ["Units", "Percent"], horizontal=True, key="tol_mode",
                   help="Original SQL used ±20 units. A percentage band is fairer across products.")
    tol = b.slider("Tolerance (± units)" if mode == "Units" else "Tolerance (± % of actual sales)",
                   5, 50, 20 if mode == "Units" else 15, key="tol")
    f = fc_df.copy()
    f["flag"] = classify_forecast(f, mode, tol)
    dev = f["units_sold_fc"] - f["demand_forecast"]
    mape = (dev.abs() / f["units_sold_fc"].replace(0, np.nan)).mean() * 100

    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Forecast bias", f"{bias_pct:+.1f}%", "Positive = forecasts higher than actual sales")
    kpi(k2, "Days over-forecast", f"{(dev < 0).mean() * 100:.0f}%")
    kpi(k3, "Mean absolute error", f"{mae:.1f} units")
    kpi(k4, "MAPE", f"{mape:.1f}%")

    a, b = st.columns(2)
    with a:
        dist = f["flag"].value_counts().reindex(FLAG_ORDER).fillna(0).reset_index()
        dist.columns = ["flag", "rows"]
        fig = px.bar(dist, x="flag", y="rows", color="flag", color_discrete_map=FLAG_COLORS, text_auto=",",
                     labels={"flag": "", "rows": "Rows"}, title="Forecast accuracy classes")
        fig.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        monthly = f.groupby("month").agg(actual=("units_sold_fc", "mean"),
                                         forecast=("demand_forecast", "mean")).reset_index()
        monthly["bias_pct"] = (monthly["forecast"] / monthly["actual"] - 1) * 100
        fig = px.line(monthly, x="month", y="bias_pct", markers=True,
                      labels={"month": "", "bias_pct": "Forecast bias (%)"}, title="Monthly forecast bias")
        fig.add_hline(y=0, line_color="grey")
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Where is over-forecasting worst?**")
    f["is_over"] = (f["flag"] == "Overforecasted").astype(float)
    f["promotion"] = np.where(f["holiday_promotion"] == 1, "Holiday / promotion", "Normal day")
    cols = st.columns(3)
    for col, dim, title in zip(cols, ["seasonality", "promotion", "weather_condition"],
                               ["By season", "By promotion", "By weather"]):
        rate = f.groupby(dim, as_index=False)["is_over"].mean()
        rate["is_over"] *= 100
        fig = px.bar(rate.sort_values("is_over", ascending=False), x=dim, y="is_over", text_auto=".1f",
                     labels={dim: "", "is_over": "Over-forecast rate (%)"}, title=title,
                     color_discrete_sequence=["#C62828"])
        fig.update_layout(height=320)
        col.plotly_chart(fig, use_container_width=True)

    f["forecast_bucket"] = pd.cut(f["demand_forecast"], [0, 50, 100, 150, 200, 1000],
                                  labels=["0–50", "50–100", "100–150", "150–200", "200+"])
    bucket = f.groupby("forecast_bucket", observed=True, as_index=False)["is_over"].mean()
    bucket["is_over"] *= 100
    fig = px.bar(bucket, x="forecast_bucket", y="is_over", text_auto=".1f", color_discrete_sequence=["#C62828"],
                 labels={"forecast_bucket": "Forecast size (units)", "is_over": "Over-forecast rate (%)"},
                 title="Over-forecast rate by forecast size")
    fig.update_layout(height=320)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("With a fixed ±units band, large forecasts are flagged far more often. Switch to Percent to compare.")

# ----------------------------------------------------------------------------
# 5. ML model
# ----------------------------------------------------------------------------
with tabs[4]:
    st.subheader("XGBoost forecast-accuracy classifier")
    st.markdown(
        "Predicts whether a forecast will be **Accurate**, **Overforecasted** or **Underforecasted** "
        "(±20 units) from information known in advance: `demand_forecast`, `price`, `discount`, "
        "`Holiday_Promotion`, `weather_condition`, `seasonality`. Stratified 80/20 split, 109,500 rows."
    )
    # Test-set confusion matrix produced by train.py (21,900 rows)
    cm = np.array([[15654, 543, 0], [5196, 499, 1], [0, 7, 0]])
    a, b = st.columns([1.1, 1])
    with a:
        fig = px.imshow(cm, x=FLAG_ORDER, y=FLAG_ORDER, text_auto=",", color_continuous_scale="Blues",
                        labels={"x": "Predicted", "y": "Actual", "color": "Rows"},
                        title="Confusion matrix (test set, 21,900 rows)")
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        tp = np.diag(cm)
        precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(3), where=cm.sum(axis=0) > 0)
        recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(3), where=cm.sum(axis=1) > 0)
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(3), where=(precision + recall) > 0)
        metrics = pd.DataFrame({"Class": FLAG_ORDER, "Support": cm.sum(axis=1),
                                "Precision": precision, "Recall": recall, "F1": f1})
        st.dataframe(metrics.style.format({"Support": "{:,}", "Precision": "{:.1%}", "Recall": "{:.1%}",
                                           "F1": "{:.2f}"}), hide_index=True, use_container_width=True)
        acc = tp.sum() / cm.sum()
        baseline = cm[0].sum() / cm.sum()
        m1, m2, m3 = st.columns(3)
        kpi(m1, "Test accuracy", f"{acc:.1%}", "Train accuracy was 76%")
        kpi(m2, "Majority baseline", f"{baseline:.1%}", "Always predicting 'Accurate'")
        kpi(m3, "Macro F1", f"{f1.mean():.2f}")
        over_base = cm[1].sum() / cm.sum()
        st.info(
            f"When the model flags **Overforecasted** it is right **{precision[1]:.1%}** of the time, "
            f"vs a **{over_base:.1%}** base rate (+{(precision[1] - over_base) * 100:.1f} pts). "
            f"It catches only {recall[1]:.1%} of over-forecasts: class imbalance is the next thing to fix."
        )

    if "forecast_predicted_flag" in df.columns:
        st.markdown("**Predicted vs actual class on the selected data**")
        st.caption("Note: these predictions cover all rows, including the 80% used for training.")
        ct = pd.crosstab(df["forecast_accuracy_flag"], df["forecast_predicted_flag"]).reindex(
            index=FLAG_ORDER, columns=FLAG_ORDER).fillna(0).astype(int)
        st.dataframe(ct, use_container_width=True)

    with st.expander("Next improvements"):
        st.markdown(
            "- Class weights or SMOTE (training data only) and threshold tuning for the Over class\n"
            "- Judge by macro-F1 and per-class recall, not accuracy\n"
            "- Percentage tolerance band instead of ±20 units; or predict the deviation with regression\n"
            "- Lag and rolling-sales features, day of week, store / product IDs, price vs competitor gap\n"
            "- Time-based split (train 2022, test 2023)"
        )

# ----------------------------------------------------------------------------
# 6. Data
# ----------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Download filtered data")
    a, b, c = st.columns(3)
    a.download_button("Turnover table (CSV)", turn.to_csv(index=False).encode("utf-8"),
                      "inventory_turnover.csv", "text/csv")
    b.download_button("Low-stock alerts (CSV)", alerts_end.to_csv(index=False).encode("utf-8"),
                      "low_stock_alerts.csv", "text/csv")
    c.download_button("Filtered daily data (CSV)", df.drop(columns=["month"]).to_csv(index=False).encode("utf-8"),
                      "inventory_filtered.csv", "text/csv")
    st.dataframe(df.drop(columns=["month"]).head(500), hide_index=True, use_container_width=True)
    st.caption("Preview of the first 500 rows.")

st.markdown("---")
st.caption("StockSmart · Data: Urban Retail Co. inventory_forecasting dataset (2022–2023) · "
           "Built with SQL, Python, Plotly and Streamlit")
