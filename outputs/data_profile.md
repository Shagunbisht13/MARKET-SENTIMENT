# Data Profile

| Dataset | Rows | Columns | Missing | Duplicates |
|---------|------|---------|---------|------------|
| Sentiment | 2644 | 5 | 0 | 0 |
| Trades | 211224 | 22 | 0 | 0 |

- Unique trader accounts: **32**
- Trader activity window: **2023-05-01** to **2025-05-01**
- Overlapping calendar days (after merge): see merged dataset

### Sentiment classification distribution

classification
Fear             781
Greed            633
Extreme Fear     508
Neutral          396
Extreme Greed    326

### Note on leverage
The Hyperliquid export does not include a leverage column. We use **median trade size (USD)** as a behavioral proxy for position sizing / risk appetite.