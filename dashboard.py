"""Lightweight Streamlit dashboard for sentiment vs trader analysis."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

st.set_page_config(page_title="Sentiment vs Trader Performance", layout="wide")
st.title("Trader Performance vs Market Sentiment")
st.caption("Hyperliquid traders × Bitcoin Fear & Greed Index")

merged_path = OUT / "merged_daily_metrics.csv"
comparison_path = OUT / "fear_vs_greed_comparison.csv"
segment_path = OUT / "segment_summary.csv"

if not merged_path.exists():
    st.error("Run `python run_analysis.py` first to generate outputs.")
    st.stop()

merged = pd.read_csv(merged_path, parse_dates=["date"])
comparison = pd.read_csv(comparison_path) if comparison_path.exists() else None
segments = pd.read_csv(segment_path) if segment_path.exists() else None

fg = merged[merged["sentiment_bucket"].isin(["Fear", "Greed"])]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Account-days", f"{len(merged):,}")
col2.metric("Traders", merged["Account"].nunique())
col3.metric("Calendar days", merged["date"].nunique())
col4.metric("Fear-day avg PnL", f"${fg.loc[fg['sentiment_bucket']=='Fear','daily_pnl'].mean():,.0f}")

st.sidebar.header("Filters")
sentiment_filter = st.sidebar.multiselect(
    "Sentiment bucket",
    options=sorted(merged["sentiment_bucket"].dropna().unique()),
    default=["Fear", "Greed"],
)
account_filter = st.sidebar.selectbox("Account", ["All"] + sorted(merged["Account"].unique()))

filtered = merged[merged["sentiment_bucket"].isin(sentiment_filter)]
if account_filter != "All":
    filtered = filtered[filtered["Account"] == account_filter]

tab1, tab2, tab3 = st.tabs(["Performance", "Behavior", "Segments"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(filtered, x="sentiment_bucket", y="daily_pnl", title="Daily PnL by Sentiment")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.box(filtered, x="sentiment_bucket", y="win_rate", title="Win Rate by Sentiment")
        st.plotly_chart(fig, use_container_width=True)

    daily_agg = (
        filtered.groupby(["date", "sentiment_bucket", "value"])["daily_pnl"]
        .sum()
        .reset_index()
    )
    fig = px.scatter(
        daily_agg,
        x="value",
        y="daily_pnl",
        color="sentiment_bucket",
        title="Fear & Greed Index vs Aggregate Daily PnL",
        labels={"value": "Index", "daily_pnl": "Total PnL (USD)"},
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(filtered, x="sentiment_bucket", y="n_trades", title="Trades per Day")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.box(filtered, x="sentiment_bucket", y="long_short_ratio", title="Long/Short Ratio")
        st.plotly_chart(fig, use_container_width=True)

    if comparison is not None:
        st.subheader("Fear vs Greed — Statistical Comparison")
        st.dataframe(comparison.style.format({"p_value": "{:.4f}", "fear_mean": "{:.2f}", "greed_mean": "{:.2f}"}))

with tab3:
    if segments is not None:
        fig = px.bar(
            segments,
            x="size_segment",
            y="avg_pnl",
            color="sentiment_bucket",
            barmode="group",
            title="Avg Daily PnL by Size Segment",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(segments)
    else:
        st.info("Segment summary not found.")

st.sidebar.markdown("---")
st.sidebar.markdown("**Run locally:** `streamlit run dashboard.py`")
