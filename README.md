# Trader Performance vs Market Sentiment

**Primetrade.ai — Data Science Intern Round-0 Assignment**

Analyze how Bitcoin **Fear & Greed** sentiment relates to trader behavior and performance on **Hyperliquid**.

---

## Setup

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd MARKET-SENTIMENT
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download datasets

Place the two CSV files in the `data/` folder:

| File | Source |
|------|--------|
| `data/bitcoin_sentiment.csv` | [Google Drive — Sentiment](https://drive.google.com/file/d/1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf/view?usp=sharing) |
| `data/hyperliquid_traders.csv` | [Google Drive — Traders](https://drive.google.com/file/d/1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs/view?usp=sharing) |

Or download automatically with gdown:

```bash
gdown 1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf -O data/bitcoin_sentiment.csv
gdown 1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs -O data/hyperliquid_traders.csv
```

---

## How to Run

### Option A — Jupyter Notebook (preferred for exploration)

```bash
jupyter notebook analysis.ipynb
```

Run all cells top-to-bottom. Charts are saved to `outputs/`.

### Option B — Python script (reproducible pipeline)

```bash
python run_analysis.py
```

This generates all charts, CSV tables, and the write-up in `outputs/` and `WRITEUP.md`.

### Option C — Streamlit dashboard (bonus)

```bash
pip install streamlit plotly
streamlit run dashboard.py
```

---

## Project Structure

```
MARKET-SENTIMENT/
├── analysis.ipynb          # Main analysis notebook
├── run_analysis.py         # Reproducible script (Parts A–C + bonus)
├── WRITEUP.md              # 1-page summary (methodology, insights, strategies)
├── requirements.txt
├── data/                   # Raw CSVs (not committed — download separately)
└── outputs/                # Generated charts and tables
    ├── fig1_fear_vs_greed.png
    ├── fig2_sentiment_vs_pnl.png
    ├── fig3_segments.png
    ├── fig4_clusters.png
    ├── fear_vs_greed_comparison.csv
    ├── segment_summary.csv
    └── data_profile.md
```

---

## Summary

See **[WRITEUP.md](WRITEUP.md)** for methodology, key insights, and strategy recommendations.

### Quick findings

- **2,340** account-day records merged across **32 traders** and **479 days**
- Fear days: more trades, heavier long bias, slightly higher mean PnL
- High-size and low-size traders perform better in opposite sentiment regimes
- Recommended rules: segment-specific sizing by sentiment; cap long bias during Fear

---

## Author

Shagun — Primetrade.ai Data Science Intern Application
