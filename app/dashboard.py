"""Step 11: the dashboard. It only reads saved results; no model runs here.

Run from the project root:  streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config                                                   # noqa: E402
from src.evaluate import Q_COLS                                          # noqa: E402
from src.inventory import best_quantile, order_quantity, summarise       # noqa: E402

NAMES = {
    "chronos3base_cov": "Chronos-3 + covariates",
    "chronos3base": "Chronos-3",
    "patchtst": "PatchTST",
    "chronos2_cov": "Chronos-2 + covariates",
    "chronos2": "Chronos-2",
    "lightgbm": "LightGBM",
    "seasonal_naive": "Seasonal naive",
}
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#b9b9b9", "#191919", "#666666"
TYPES = ["smooth", "erratic", "intermittent", "lumpy"]

st.set_page_config(page_title="Demand forecasting", layout="wide")


# ---------- data ----------
@st.cache_data
def load_table(file, index=0):
    return pd.read_csv(config.RESULTS / file, index_col=index)


@st.cache_data
def load_sales():
    return pd.read_parquet(config.RESULTS / "app_data.parquet")


@st.cache_data
def load_forecasts():
    """{model: [calibrated test forecast per seed]} with price, date and demand type attached."""
    extra = load_sales()[["item_id", "d", "date", "sell_price", "demand_type"]]
    models = {}
    for path in sorted((config.RESULTS / "calibrated").glob("*_seed*.parquet")):
        f = pd.read_parquet(path)
        f["item_id"] = f["item_id"].astype(str)
        models.setdefault(path.stem.rsplit("_seed", 1)[0], []).append(f.merge(extra, on=["item_id", "d"]))
    return {m: models[m] for m in NAMES if m in models}


@st.cache_data
def costs(shortage, holding):
    """Test cost of every model for these costs, averaged over seeds."""
    level, rows = best_quantile(shortage, holding), {}
    for model, seeds in load_forecasts().items():
        runs = [summarise(f["sales"].to_numpy(), f["sell_price"].to_numpy(),
                          order_quantity(f[Q_COLS].to_numpy(), level), shortage, holding) for f in seeds]
        rows[NAMES[model]] = pd.DataFrame(runs).mean()
    return pd.DataFrame(rows).T.sort_values("cost")


# ---------- charts ----------
def style(fig, height, x_title=None, y_title=None, left=185):
    fig.update_layout(height=height, margin=dict(l=left, r=40, t=30, b=55), plot_bgcolor="white",
                      paper_bgcolor="white", font=dict(color=INK, size=14), hovermode="closest",
                      legend=dict(orientation="h", y=1.13, x=0), bargap=0.45)
    fig.update_xaxes(title=x_title, gridcolor="#ececec", zeroline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(title=y_title, gridcolor="#ececec", zeroline=False, tickfont=dict(color=INK))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def ranked_bars(values, text, x_title, highlight=None, height=330):
    """Horizontal bars, best at the top. The best one is blue, the rest grey."""
    highlight = values.index[0] if highlight is None else highlight
    v, t = values[::-1], text[::-1]
    fig = go.Figure(go.Bar(x=v, y=v.index, orientation="h", text=t, textposition="outside",
                           marker=dict(color=[BLUE if i == highlight else GREY for i in v.index], cornerradius=4),
                           hovertemplate="%{y}: %{text}<extra></extra>", cliponaxis=False))
    fig = style(fig, height, x_title)
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(range=[0, float(v.max()) * 1.15])
    return fig


# ---------- pages ----------
def overview():
    st.title("How much should the store order?")
    st.write("Daily demand forecasts for 1,437 food products in one Walmart store (M5 data, store CA_3), "
             "28 days ahead, tested on 25 April to 22 May 2016.")
    overall, table = load_table("overall_test.csv"), costs(0.40, 0.10)
    calibration = load_table("calibration_test.csv").set_index("when", append=True)
    best, naive = table.index[0], table.loc["Seasonal naive", "cost"]
    key = {v: k for k, v in NAMES.items()}[best]

    a, b, c = st.columns([1.5, 1, 1])
    a.metric("Best model", best)
    b.metric("Stock cost saved vs seasonal naive", f"{100 * (1 - table['cost'].iloc[0] / naive):.0f}%")
    c.metric("Forecast error vs seasonal naive",
             f"{100 * (overall.loc[key, 'pinball'] / overall.loc['seasonal_naive', 'pinball'] - 1):.0f}%",
             help="Pinball loss: the quality of the whole forecast range. Lower is better.")

    st.subheader("Cost of each model's orders over 28 days")
    show(ranked_bars(table["cost"], [f"${v:,.0f}" for v in table["cost"]], "Total cost ($)"))
    st.caption("Assumes a missed sale costs 40% of the price and a leftover unit costs 10%. "
               "Change this on the Inventory what-if page.")

    st.subheader("All results")
    full = pd.DataFrame({
        "Average miss (units)": overall["mae"].map("{:.2f}".format),
        "Pinball loss": overall["pinball"].map("{:.3f}".format),
        "Coverage of the 90% range": (100 * calibration["coverage"].xs("after", level="when")).round(1).astype(str) + "%",
    }).rename(index=NAMES)
    full["Order cost"] = table["cost"].map("${:,.0f}".format)
    st.dataframe(full.loc[table.index], width="stretch")


def explorer():
    st.title("Product explorer")
    sales, forecasts = load_sales(), load_forecasts()
    left, middle, right = st.columns(3)
    kind = left.selectbox("Kind of demand", ["all"] + TYPES)
    pool = sales if kind == "all" else sales[sales["demand_type"] == kind]
    order = pool.groupby("item_id")["sales"].sum().sort_values(ascending=False).index
    item = middle.selectbox("Product (best sellers first)", order)
    model = right.selectbox("Model", list(forecasts), format_func=NAMES.get)

    past = sales[(sales["item_id"] == item) & (sales["d"] <= config.CAL_END)]
    f = forecasts[model][0]
    f = f[f["item_id"] == item].sort_values("d")

    fig = go.Figure()
    fig.add_scatter(x=f["date"], y=f["q0.95"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=f["date"], y=f["q0.05"], line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(37,125,224,0.18)", name="90% range", hoverinfo="skip")
    fig.add_scatter(x=pd.concat([past["date"], f["date"]]), y=pd.concat([past["sales"], f["sales"]]),
                    line=dict(color=MUTED, width=2), name="Actual sales",
                    hovertemplate="Actual: %{y:.0f}<extra></extra>")
    fig.add_scatter(x=f["date"], y=f["q0.5"], line=dict(color=BLUE, width=2), name="Forecast (middle)",
                    customdata=f[["q0.05", "q0.95"]],
                    hovertemplate="Forecast: %{y:.1f} (range %{customdata[0]:.0f} to %{customdata[1]:.0f})<extra></extra>")
    fig = style(fig, 420, y_title="Units sold per day", left=65)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(rangemode="tozero")
    show(fig)

    inside = ((f["sales"] >= f["q0.05"]) & (f["sales"] <= f["q0.95"])).sum()
    a, b, c = st.columns(3)
    a.metric("Units forecast over 28 days", f"{f['q0.5'].sum():,.0f}",
             help="The sum of the middle forecasts. For slow products this runs low, because the middle of most days is 0.")
    b.metric("Units actually sold", f"{f['sales'].sum():,.0f}")
    c.metric("Days inside the 90% range", f"{inside} of {len(f)}")
    with st.expander("Show the numbers"):
        shown = f[["date", "sales", "q0.05", "q0.5", "q0.95"]].copy()
        shown["date"] = shown["date"].dt.strftime("%a %d %b %Y")
        shown.columns = ["Date", "Actual", "Low (5%)", "Middle", "High (95%)"]
        st.dataframe(shown.round(1), hide_index=True, width="stretch")


def comparison():
    st.title("Model comparison")
    st.subheader("Is each model really better than LightGBM?")
    gaps = load_table("gaps_test.csv").rename(index=NAMES)[::-1]
    colours = [GREY if r == "no" else (BLUE if g < 0 else ORANGE) for r, g in zip(gaps["real?"], gaps["gap_%"])]
    fig = go.Figure(go.Scatter(
        x=gaps["gap_%"], y=gaps.index, mode="markers", marker=dict(size=12, color=colours),
        error_x=dict(type="data", symmetric=False, array=gaps["high"] - gaps["gap_%"],
                     arrayminus=gaps["gap_%"] - gaps["low"], color=MUTED, thickness=2, width=0),
        customdata=gaps[["low", "high"]],
        hovertemplate="%{y}: %{x:+.1f}% (%{customdata[0]:+.1f}% to %{customdata[1]:+.1f}%)<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    show(style(fig, 330, "Pinball loss vs LightGBM (%), left is better"))
    st.caption("Lines show the 95% interval from redrawing the products 2,000 times. Blue: clearly better. "
               "Orange: clearly worse. Grey: too close to call.")

    st.subheader("Which model suits which kind of product?")
    by_type = load_table("by_type_test.csv").rename(index=NAMES)
    kind = st.radio("Kind of demand", TYPES, horizontal=True, captions=[
        "sells most days, similar amounts", "sells most days, varying amounts",
        "sells now and then, similar amounts", "sells now and then, varying amounts"])
    v = by_type[kind].sort_values()
    show(ranked_bars(v, [f"{x:.3f}" for x in v], "Pinball loss (lower is better)"))
    with st.expander("Show all four kinds in one table"):
        st.dataframe(by_type.round(3), width="stretch")


def calibration():
    st.title("Can the ranges be trusted?")
    st.write("A 90% range should contain about 90% of actual sales. Conformal calibration measures how far off each "
             "model was in the four weeks before the test, then corrects it.")
    t = load_table("calibration_test.csv").reset_index()
    wide = t.pivot(index="model", columns="when", values="coverage").loc[list(NAMES)[::-1]].rename(index=NAMES) * 100
    fig = go.Figure()
    for name, r in wide.iterrows():
        fig.add_scatter(x=[r["before"], r["after"]], y=[name, name], mode="lines", showlegend=False,
                        line=dict(color=GREY, width=2), hoverinfo="skip")
    for when, colour, symbol in [("before", ORANGE, "circle-open"), ("after", BLUE, "circle")]:
        fig.add_scatter(x=wide[when], y=wide.index, mode="markers", name=f"{when.capitalize()} calibration",
                        marker=dict(color=colour, size=12, symbol=symbol, line=dict(width=2, color=colour)),
                        hovertemplate="%{y}, " + when + ": %{x:.1f}%<extra></extra>")
    fig.add_vline(x=90, line=dict(color=INK, width=1, dash="dash"))
    fig = style(fig, 400, "Actual sales inside the range (%), dashed line = 90% target")
    fig.update_xaxes(range=[84, 99])
    show(fig)
    st.info("Some models stay above 90% for a good reason. The low end of most ranges is 0 and sales can't go below 0, "
            "so almost nothing can miss on that side. The share above the range should be close to 5%.")
    after = t[t["when"] == "after"].set_index("model").loc[list(NAMES)].rename(index=NAMES)
    out = (100 * after[["coverage", "below", "above"]]).round(1).astype(str) + "%"
    out["width"] = after["width"].map("{:.2f}".format)
    out.columns = ["Inside the range", "Below it", "Above it", "Average width (units)"]
    out.index.name = "Model"
    st.dataframe(out, width="stretch")


def inventory():
    st.title("Inventory what-if")
    left, right = st.columns(2)
    shortage = left.slider("Cost of a missed sale (% of price)", 5, 100, 40, 5) / 100
    holding = right.slider("Cost of a leftover unit (% of price)", 5, 100, 10, 5) / 100
    level, table = best_quantile(shortage, holding), costs(shortage, holding)

    a, b, c = st.columns([1, 1.5, 1])
    a.metric("Order this percentile of the forecast", f"{100 * level:.0f}",
             help="Missed-sale cost divided by both costs added together (the newsvendor rule).")
    b.metric("Cheapest model", table.index[0])
    c.metric("Demand it meets", f"{table['demand_met_%'].iloc[0]:.0f}%")
    if not 0.05 <= level <= 0.95:
        st.warning("The forecasts stop at the 5th and 95th percentiles, so the order uses the nearest one.")
    show(ranked_bars(table["cost"], [f"${v:,.0f}" for v in table["cost"]], "Total cost over 28 days ($)"))

    st.subheader("Order list")
    forecasts = load_forecasts()
    one, two = st.columns(2)
    model = one.selectbox("Model", list(forecasts), format_func=NAMES.get)
    f = forecasts[model][0]
    day = two.selectbox("Day", sorted(f["date"].unique()), format_func=lambda x: pd.Timestamp(x).strftime("%A %d %B %Y"))
    f = f[f["date"] == day]
    orders = pd.DataFrame({
        "Product": f["item_id"], "Kind of demand": f["demand_type"], "Price ($)": f["sell_price"].round(2),
        "Middle forecast": f["q0.5"].round(1),
        "Order (units)": order_quantity(f[Q_COLS].to_numpy(), level).astype(int),
        "Actually sold": f["sales"].astype(int),
    }).sort_values("Order (units)", ascending=False)
    st.dataframe(orders, hide_index=True, width="stretch", height=320)
    st.download_button("Download this order list", orders.to_csv(index=False), "orders.csv", "text/csv")
    st.caption("Each day stands alone: leftover stock is not carried over. The costs are assumptions, not Walmart's real ones.")


PAGES = {"Overview": overview, "Product explorer": explorer, "Model comparison": comparison,
         "Calibration": calibration, "Inventory what-if": inventory}
PAGES[st.sidebar.radio("Page", list(PAGES))]()
