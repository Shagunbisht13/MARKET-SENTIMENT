# Executive Summary — Trader Performance vs Market Sentiment

## Methodology

1. **Data loading**: Bitcoin Fear & Greed index (daily) and Hyperliquid trade-level history for 32 accounts.
2. **Timestamp alignment**: Used `Timestamp IST` (not raw `Timestamp` ms) to derive trade dates; inner-joined with sentiment on calendar date.
3. **Sentiment buckets**: Mapped Extreme Fear/Fear → **Fear**, Extreme Greed/Greed → **Greed**; Neutral kept for robustness checks.
4. **Metrics**: Daily PnL, win rate, drawdown proxy (cum-PnL trough), trade count, avg size, long/short ratio per account-day.
5. **Segments**: Median trade size (high/low), trades/day (frequent/infrequent), performance consistency (win-rate stability + total PnL).
6. **Statistics**: Mann-Whitney U tests for Fear vs Greed; logistic regression (bonus) for next-day profitability.

**Merged dataset**: 2,340 account-day records across 479 days and 32 accounts.

---

## Key Insights

### 1. Performance differs between Fear and Greed regimes
- Average daily PnL on **Fear** days: **$5,185.15** vs **Greed** days: **$4,144.21** (-20.1% change).
- Win rate: Fear **61.0%** vs Greed **61.6%**.
- Statistically significant differences (p<0.05): **drawdown_proxy, n_trades, long_short_ratio**.

### 2. Traders adjust behavior with sentiment
- Avg trades/day: Fear **105.4** vs Greed **76.9** — **37% more activity** on Fear days (p=0.039).
- Long/short ratio skews heavily long on Fear days (45.2 vs 14.4 on Greed, p<0.001) — traders pile into longs when the market is fearful.
- Median trade size is similar across regimes; mean size is inflated on Fear days by a few large outliers.

### 3. Segments react differently
- **High-size traders** earn more on Fear days ($8,523 avg daily PnL) than Greed days ($3,663); **low-size traders** show the opposite ($4,415 on Greed vs $3,217 on Fear).
- High-size traders also **cut activity** on Greed days (44 vs 91 trades/day), suggesting adaptive de-risking.
- Three behavioral clusters emerge (bonus): a small group of hyper-active whales (cluster 1, ~319 trades/day), moderate long-biased traders, and smaller short-leaning accounts.

---

## Strategy Recommendations

### Rule 1 — Segment-specific sizing by sentiment regime
**High-size accounts** historically outperform on Fear days; **low-size accounts** outperform on Greed days. Use sentiment as a position-sizing dial: maintain full size for large accounts when index < 45, and favor smaller accounts when index > 55.

### Rule 2 — Normalize long bias during Fear
Fear days show a 3× higher long/short ratio despite only marginally different win rates. **Cap net long exposure** during Fear regimes (e.g., enforce 1:1 long-short notional) to reduce crowded-directional risk while preserving trade frequency.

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
