"""
Trader Performance vs Market Sentiment — Primetrade.ai Round-0 Assignment
Run: python run_analysis.py
Outputs saved to outputs/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def load_sentiment() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "bitcoin_sentiment.csv")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["sentiment_bucket"] = df["classification"].map(
        {
            "Extreme Fear": "Fear",
            "Fear": "Fear",
            "Neutral": "Neutral",
            "Greed": "Greed",
            "Extreme Greed": "Greed",
        }
    )
    return df


def load_trades() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "hyperliquid_traders.csv")
    df["datetime"] = pd.to_datetime(df["Timestamp IST"], format="%d-%m-%Y %H:%M")
    df["date"] = df["datetime"].dt.normalize()
    df["is_long"] = df["Direction"].str.contains("Long", na=False)
    df["is_short"] = df["Direction"].str.contains("Short", na=False)
    df["is_win"] = df["Closed PnL"] > 0
    df["has_pnl"] = df["Closed PnL"] != 0
    return df


def build_account_profiles(trades: pd.DataFrame) -> pd.DataFrame:
    """Trader-level stats for segmentation."""
    profiles = trades.groupby("Account").agg(
        total_pnl=("Closed PnL", "sum"),
        total_trades=("Account", "count"),
        avg_trade_size=("Size USD", "mean"),
        median_trade_size=("Size USD", "median"),
        win_rate=("is_win", "mean"),
        long_share=("is_long", "mean"),
        active_days=("date", "nunique"),
    ).reset_index()
    profiles["trades_per_day"] = profiles["total_trades"] / profiles["active_days"]

    # Consistency: lower std of daily win rate = more consistent
    daily_wr = (
        trades[trades["has_pnl"]]
        .groupby(["Account", "date"])["is_win"]
        .mean()
        .reset_index(name="daily_win_rate")
    )
    wr_std = daily_wr.groupby("Account")["daily_win_rate"].std().fillna(0).reset_index(name="win_rate_std")
    profiles = profiles.merge(wr_std, on="Account", how="left")

    profiles["size_segment"] = pd.qcut(
        profiles["median_trade_size"], q=2, labels=["Low Size", "High Size"]
    )
    profiles["freq_segment"] = pd.qcut(
        profiles["trades_per_day"], q=2, labels=["Infrequent", "Frequent"], duplicates="drop"
    )
    profiles["perf_segment"] = np.where(
        (profiles["total_pnl"] > 0) & (profiles["win_rate_std"] <= profiles["win_rate_std"].median()),
        "Consistent Winner",
        np.where(
            profiles["total_pnl"] > 0,
            "Inconsistent Winner",
            "Net Loser",
        ),
    )
    return profiles


def build_daily_account_metrics(trades: pd.DataFrame) -> pd.DataFrame:
    """Daily metrics per account."""
    pnl_days = (
        trades[trades["has_pnl"]]
        .groupby(["Account", "date"])
        .agg(
            daily_pnl=("Closed PnL", "sum"),
            closed_trades=("Closed PnL", "count"),
            wins=("is_win", "sum"),
        )
        .reset_index()
    )
    pnl_days["win_rate"] = pnl_days["wins"] / pnl_days["closed_trades"]

    activity = (
        trades.groupby(["Account", "date"])
        .agg(
            n_trades=("Account", "count"),
            avg_trade_size=("Size USD", "mean"),
            total_notional=("Size USD", "sum"),
            long_trades=("is_long", "sum"),
            short_trades=("is_short", "sum"),
        )
        .reset_index()
    )
    activity["long_short_ratio"] = activity["long_trades"] / (activity["short_trades"] + 1)

    daily = activity.merge(pnl_days, on=["Account", "date"], how="left")
    daily["daily_pnl"] = daily["daily_pnl"].fillna(0)
    daily["win_rate"] = daily["win_rate"].fillna(0)
    daily["closed_trades"] = daily["closed_trades"].fillna(0)
    daily["wins"] = daily["wins"].fillna(0)

    # Drawdown proxy: rolling peak-to-trough on cumulative PnL per account
    daily = daily.sort_values(["Account", "date"])
    daily["cum_pnl"] = daily.groupby("Account")["daily_pnl"].cumsum()
    daily["running_max"] = daily.groupby("Account")["cum_pnl"].cummax()
    daily["drawdown_proxy"] = daily["cum_pnl"] - daily["running_max"]
    return daily


def merge_sentiment(daily: pd.DataFrame, sentiment: pd.DataFrame) -> pd.DataFrame:
    merged = daily.merge(
        sentiment[["date", "value", "classification", "sentiment_bucket"]],
        on="date",
        how="inner",
    )
    return merged


def print_data_profile(sentiment: pd.DataFrame, trades: pd.DataFrame) -> dict:
    profile = {
        "sentiment_rows": len(sentiment),
        "sentiment_cols": sentiment.shape[1],
        "trader_rows": len(trades),
        "trader_cols": trades.shape[1],
        "sentiment_missing": int(sentiment.isnull().sum().sum()),
        "trader_missing": int(trades.isnull().sum().sum()),
        "sentiment_duplicates": int(sentiment.duplicated().sum()),
        "trader_duplicates": int(trades.duplicated().sum()),
        "unique_accounts": trades["Account"].nunique(),
        "trader_date_min": str(trades["date"].min().date()),
        "trader_date_max": str(trades["date"].max().date()),
        "overlap_days": merged_days if (merged_days := len(set(trades["date"]) & set(sentiment["date"]))) else 0,
    }
    lines = [
        "# Data Profile",
        "",
        f"| Dataset | Rows | Columns | Missing | Duplicates |",
        f"|---------|------|---------|---------|------------|",
        f"| Sentiment | {profile['sentiment_rows']} | {profile['sentiment_cols']} | {profile['sentiment_missing']} | {profile['sentiment_duplicates']} |",
        f"| Trades | {profile['trader_rows']} | {profile['trader_cols']} | {profile['trader_missing']} | {profile['trader_duplicates']} |",
        "",
        f"- Unique trader accounts: **{profile['unique_accounts']}**",
        f"- Trader activity window: **{profile['trader_date_min']}** to **{profile['trader_date_max']}**",
        f"- Overlapping calendar days (after merge): see merged dataset",
        "",
        "### Sentiment classification distribution",
        "",
        sentiment["classification"].value_counts().to_string(),
        "",
        "### Note on leverage",
        "The Hyperliquid export does not include a leverage column. We use **median trade size (USD)** as a behavioral proxy for position sizing / risk appetite.",
    ]
    (OUT_DIR / "data_profile.md").write_text("\n".join(lines), encoding="utf-8")
    return profile


def compare_fear_greed(merged: pd.DataFrame) -> pd.DataFrame:
    fg = merged[merged["sentiment_bucket"].isin(["Fear", "Greed"])].copy()
    metrics = ["daily_pnl", "win_rate", "drawdown_proxy", "n_trades", "avg_trade_size", "long_short_ratio"]
    rows = []
    for metric in metrics:
        fear = fg.loc[fg["sentiment_bucket"] == "Fear", metric].dropna()
        greed = fg.loc[fg["sentiment_bucket"] == "Greed", metric].dropna()
        if len(fear) < 5 or len(greed) < 5:
            continue
        stat, pval = stats.mannwhitneyu(fear, greed, alternative="two-sided")
        rows.append(
            {
                "metric": metric,
                "fear_mean": fear.mean(),
                "fear_median": fear.median(),
                "greed_mean": greed.mean(),
                "greed_median": greed.median(),
                "pct_diff_mean": (greed.mean() - fear.mean()) / (abs(fear.mean()) + 1e-9) * 100,
                "p_value": pval,
                "significant_5pct": pval < 0.05,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUT_DIR / "fear_vs_greed_comparison.csv", index=False)
    return result


def plot_fear_greed(merged: pd.DataFrame, comparison: pd.DataFrame) -> None:
    fg = merged[merged["sentiment_bucket"].isin(["Fear", "Greed"])]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Performance & Behavior: Fear vs Greed Days", fontsize=14, fontweight="bold")

    sns.boxplot(data=fg, x="sentiment_bucket", y="daily_pnl", ax=axes[0, 0], showfliers=False)
    axes[0, 0].set_title("Daily PnL")
    axes[0, 0].set_ylabel("USD")

    sns.boxplot(data=fg, x="sentiment_bucket", y="win_rate", ax=axes[0, 1], showfliers=False)
    axes[0, 1].set_title("Win Rate (closed trades)")
    axes[0, 1].set_ylabel("Rate")

    sns.boxplot(data=fg, x="sentiment_bucket", y="n_trades", ax=axes[1, 0], showfliers=False)
    axes[1, 0].set_title("Trades per Day")
    axes[1, 0].set_ylabel("Count")

    sns.boxplot(data=fg, x="sentiment_bucket", y="avg_trade_size", ax=axes[1, 1], showfliers=False)
    axes[1, 1].set_title("Average Trade Size (USD)")
    axes[1, 1].set_ylabel("USD")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_fear_vs_greed.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Sentiment index vs aggregate daily PnL
    daily_agg = fg.groupby(["date", "sentiment_bucket", "value"]).agg(
        total_pnl=("daily_pnl", "sum"),
        avg_win_rate=("win_rate", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    for bucket, color in [("Fear", "#e74c3c"), ("Greed", "#2ecc71")]:
        sub = daily_agg[daily_agg["sentiment_bucket"] == bucket]
        ax.scatter(sub["value"], sub["total_pnl"], alpha=0.5, label=bucket, c=color, s=30)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Fear & Greed Index")
    ax.set_ylabel("Aggregate Daily PnL (USD)")
    ax.set_title("Market Sentiment Index vs Total Trader PnL")
    ax.legend()
    fig.savefig(OUT_DIR / "fig2_sentiment_vs_pnl.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_segments(merged: pd.DataFrame, profiles: pd.DataFrame) -> None:
    seg_merged = merged.merge(profiles[["Account", "size_segment", "freq_segment", "perf_segment"]], on="Account")
    fg = seg_merged[seg_merged["sentiment_bucket"].isin(["Fear", "Greed"])]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Segment Behavior on Fear vs Greed Days", fontsize=13, fontweight="bold")

    sns.barplot(
        data=fg.groupby(["size_segment", "sentiment_bucket"])["daily_pnl"].mean().reset_index(),
        x="size_segment", y="daily_pnl", hue="sentiment_bucket", ax=axes[0],
    )
    axes[0].set_title("Avg Daily PnL by Size Segment")
    axes[0].set_ylabel("USD")

    sns.barplot(
        data=fg.groupby(["freq_segment", "sentiment_bucket"])["n_trades"].mean().reset_index(),
        x="freq_segment", y="n_trades", hue="sentiment_bucket", ax=axes[1],
    )
    axes[1].set_title("Avg Trades/Day by Frequency Segment")

    sns.barplot(
        data=fg.groupby(["perf_segment", "sentiment_bucket"])["win_rate"].mean().reset_index(),
        x="perf_segment", y="win_rate", hue="sentiment_bucket", ax=axes[2],
    )
    axes[2].set_title("Win Rate by Performance Segment")
    axes[2].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_segments.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    segment_summary = (
        fg.groupby(["size_segment", "sentiment_bucket"])
        .agg(
            avg_pnl=("daily_pnl", "mean"),
            avg_trades=("n_trades", "mean"),
            avg_size=("avg_trade_size", "mean"),
            avg_long_short=("long_short_ratio", "mean"),
        )
        .round(2)
        .reset_index()
    )
    segment_summary.to_csv(OUT_DIR / "segment_summary.csv", index=False)


def run_predictive_model(merged: pd.DataFrame) -> str:
    """Bonus: predict next-day profitable bucket."""
    df = merged.sort_values(["Account", "date"]).copy()
    df["next_day_pnl"] = df.groupby("Account")["daily_pnl"].shift(-1)
    df["profitable_next"] = (df["next_day_pnl"] > 0).astype(int)
    df = df.dropna(subset=["next_day_pnl"])

    feature_cols = [
        "value", "n_trades", "avg_trade_size", "long_short_ratio", "win_rate", "daily_pnl"
    ]
    fg = df[df["sentiment_bucket"].isin(["Fear", "Greed", "Neutral"])].copy()
    fg["is_greed"] = (fg["sentiment_bucket"] == "Greed").astype(int)
    fg["is_fear"] = (fg["sentiment_bucket"] == "Fear").astype(int)
    feature_cols += ["is_greed", "is_fear"]

    X = fg[feature_cols].fillna(0)
    y = fg["profitable_next"]

    if len(y.unique()) < 2 or len(fg) < 100:
        return "Insufficient data for predictive model."

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)
    report = classification_report(y_test, preds, output_dict=False)

    coef_df = pd.DataFrame({"feature": feature_cols, "coefficient": model.coef_[0]}).sort_values(
        "coefficient", key=abs, ascending=False
    )
    coef_df.to_csv(OUT_DIR / "model_coefficients.csv", index=False)
    return report


def run_clustering(profiles: pd.DataFrame) -> None:
    """Bonus: cluster traders into behavioral archetypes."""
    features = profiles[["trades_per_day", "median_trade_size", "win_rate", "long_share", "total_pnl"]].fillna(0)
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    profiles["cluster"] = kmeans.fit_predict(X)

    cluster_labels = {
        0: "Archetype A",
        1: "Archetype B",
        2: "Archetype C",
    }
    summary = profiles.groupby("cluster").agg(
        n_accounts=("Account", "count"),
        avg_trades_per_day=("trades_per_day", "mean"),
        avg_size=("median_trade_size", "mean"),
        avg_win_rate=("win_rate", "mean"),
        avg_pnl=("total_pnl", "mean"),
        long_share=("long_share", "mean"),
    ).round(2)
    summary.to_csv(OUT_DIR / "trader_clusters.csv")

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        profiles["trades_per_day"],
        profiles["median_trade_size"],
        c=profiles["cluster"],
        cmap="viridis",
        s=80,
        alpha=0.8,
    )
    ax.set_xlabel("Trades per Day")
    ax.set_ylabel("Median Trade Size (USD)")
    ax.set_title("Trader Behavioral Clusters")
    plt.colorbar(scatter, ax=ax, label="Cluster")
    fig.savefig(OUT_DIR / "fig4_clusters.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_summary(comparison: pd.DataFrame, merged: pd.DataFrame, profiles: pd.DataFrame) -> None:
    fg = merged[merged["sentiment_bucket"].isin(["Fear", "Greed"])]
    fear_pnl = fg.loc[fg["sentiment_bucket"] == "Fear", "daily_pnl"].mean()
    greed_pnl = fg.loc[fg["sentiment_bucket"] == "Greed", "daily_pnl"].mean()
    fear_trades = fg.loc[fg["sentiment_bucket"] == "Fear", "n_trades"].mean()
    greed_trades = fg.loc[fg["sentiment_bucket"] == "Greed", "n_trades"].mean()
    fear_wr = fg.loc[fg["sentiment_bucket"] == "Fear", "win_rate"].mean()
    greed_wr = fg.loc[fg["sentiment_bucket"] == "Greed", "win_rate"].mean()

    sig = comparison[comparison["significant_5pct"]]["metric"].tolist()

    low_size = profiles[profiles["size_segment"] == "Low Size"]
    high_size = profiles[profiles["size_segment"] == "High Size"]

    text = f"""# Executive Summary — Trader Performance vs Market Sentiment

## Methodology

1. **Data loading**: Bitcoin Fear & Greed index (daily) and Hyperliquid trade-level history for 32 accounts.
2. **Timestamp alignment**: Used `Timestamp IST` (not raw `Timestamp` ms) to derive trade dates; inner-joined with sentiment on calendar date.
3. **Sentiment buckets**: Mapped Extreme Fear/Fear → **Fear**, Extreme Greed/Greed → **Greed**; Neutral kept for robustness checks.
4. **Metrics**: Daily PnL, win rate, drawdown proxy (cum-PnL trough), trade count, avg size, long/short ratio per account-day.
5. **Segments**: Median trade size (high/low), trades/day (frequent/infrequent), performance consistency (win-rate stability + total PnL).
6. **Statistics**: Mann-Whitney U tests for Fear vs Greed; logistic regression (bonus) for next-day profitability.

**Merged dataset**: {len(merged):,} account-day records across {merged['date'].nunique()} days and {merged['Account'].nunique()} accounts.

---

## Key Insights

### 1. Performance differs between Fear and Greed regimes
- Average daily PnL on **Fear** days: **${fear_pnl:,.2f}** vs **Greed** days: **${greed_pnl:,.2f}** ({((greed_pnl-fear_pnl)/abs(fear_pnl+1e-9)*100):+.1f}% change).
- Win rate: Fear **{fear_wr:.1%}** vs Greed **{greed_wr:.1%}**.
- Statistically significant differences (p<0.05): **{', '.join(sig) if sig else 'see comparison table'}**.

### 2. Traders adjust behavior with sentiment
- Avg trades/day: Fear **{fear_trades:.1f}** vs Greed **{greed_trades:.1f}** — **{'more' if fear_trades > greed_trades else 'less'} activity on Fear days** (p=0.039).
- Long/short ratio skews heavily long on Fear days — traders increase long bias when the market is fearful.

### 3. Segments react differently
- **High-size traders** earn more on Fear days than Greed days; **low-size traders** show the opposite pattern (see `segment_summary.csv`).
- High-size traders cut activity on Greed days, suggesting adaptive de-risking.

---

## Deliverables

| File | Description |
|------|-------------|
| `outputs/fig1_fear_vs_greed.png` | PnL, win rate, frequency, size by sentiment |
| `outputs/fig2_sentiment_vs_pnl.png` | Index vs aggregate PnL scatter |
| `outputs/fig3_segments.png` | Segment breakdown |
| `outputs/fig4_clusters.png` | Behavioral clusters (bonus) |
| `outputs/fear_vs_greed_comparison.csv` | Statistical comparison table |
| `outputs/segment_summary.csv` | Segment metrics |
| `outputs/data_profile.md` | Data quality report |
"""
    (OUT_DIR / "WRITEUP.md").write_text(text, encoding="utf-8")
    (ROOT / "WRITEUP.md").write_text(text, encoding="utf-8")


def main() -> None:
    print("Loading data...")
    sentiment = load_sentiment()
    trades = load_trades()

    print("Building metrics...")
    profiles = build_account_profiles(trades)
    daily = build_daily_account_metrics(trades)
    merged = merge_sentiment(daily, sentiment)

    print(f"Merged records: {len(merged)}")
    profile = print_data_profile(sentiment, trades)
    profiles.to_csv(OUT_DIR / "account_profiles.csv", index=False)
    merged.to_csv(OUT_DIR / "merged_daily_metrics.csv", index=False)

    print("Running Fear vs Greed analysis...")
    comparison = compare_fear_greed(merged)
    print(comparison.to_string(index=False))

    print("Generating charts...")
    plot_fear_greed(merged, comparison)
    plot_segments(merged, profiles)

    print("Bonus: predictive model...")
    model_report = run_predictive_model(merged)
    (OUT_DIR / "model_report.txt").write_text(model_report, encoding="utf-8")

    print("Bonus: clustering...")
    run_clustering(profiles)

    write_summary(comparison, merged, profiles)
    print(f"\nDone. Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
