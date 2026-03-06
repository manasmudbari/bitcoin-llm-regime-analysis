# Week 1: Data Collection

## Overview
Collect and organize all data needed for the Bitcoin regime analysis research.

---

## Task 1: Download Bitcoin OHLCV Data

### Objective
Download hourly Bitcoin price data from 2017-01-01 to present.

### Data Fields Needed
- Timestamp
- Open
- High
- Low
- Close
- Volume

### Suggested Approach
```python
# Use ccxt library or similar
import ccxt
import pandas as pd

exchange = ccxt.coinbase()
# Fetch OHLCV data in chunks
# Save to: bitcoin_ohlcv_hourly.csv
```

### Alternative Sources
- Coinbase Pro API
- CryptoCompare API
- Yahoo Finance (BTC-USD)
- Binance API

### Deliverable
- File: `bitcoin_ohlcv_hourly.csv`
- Columns: timestamp, open, high, low, close, volume
- Date range: 2017-01-01 to present
- Frequency: hourly

### Validation Checklist
- [ ] Data starts from 2017
- [ ] No missing hours (check for gaps)
- [ ] Volume > 0 for all rows
- [ ] Prices look reasonable (no obvious errors)

---

## Task 2: Collect Major Bitcoin News Headlines

### Objective
Compile 50 major Bitcoin news events with dates that likely caused regime changes.

### What to Include
- Regulatory announcements (SEC, China bans, ETF approvals)
- Exchange events (hacks, launches, bankruptcies)
- Adoption news (Tesla, El Salvador, institutional buyers)
- Protocol events (halvings, forks)
- Market crashes/manipulation events

### Suggested Approach
1. Visit CoinDesk "Bitcoin" archive
2. Visit CryptoPanic historical timeline
3. Check Wikipedia "History of Bitcoin"
4. Manually select 50 most impactful headlines

### Format
```csv
date,headline,category
2017-09-04,"China bans ICOs",regulatory
2017-12-17,"Bitcoin reaches $20000",milestone
2018-01-26,"Coincheck hacked for $500M",exchange
...
```

### Deliverable
- File: `bitcoin_news_events.csv`
- Columns: date, headline, category
- 50+ major events from 2017-present

### Validation Checklist
- [ ] At least 50 events
- [ ] Events span 2017-2024
- [ ] Dates are accurate (YYYY-MM-DD format)
- [ ] Mix of regulatory, exchange, adoption, protocol events

---

## Task 3: Create Manual Regime Labels

### Objective
Label distinct market regimes based on known Bitcoin history.

### Regime Definitions

**Regime 1: Retail Mania 2017** (2017-09-01 to 2018-01-31)
- Characteristics: FOMO-driven, retail heavy, social media hype
- Key events: Run to $20k, ICO boom

**Regime 2: Crypto Winter** (2018-02-01 to 2019-03-31)
- Characteristics: Bear market, low liquidity, capitulation
- Key events: Exchange hacks, regulatory FUD

**Regime 3: Institutional Accumulation** (2019-04-01 to 2020-02-29)
- Characteristics: Quiet accumulation, derivatives launch
- Key events: Bakkt, Grayscale buying

**Regime 4: COVID Liquidity Era** (2020-03-01 to 2021-04-30)
- Characteristics: Macro correlation, inflation hedge narrative
- Key events: COVID crash, institutional adoption

**Regime 5: El Salvador / Mature Market** (2021-05-01 to 2021-11-30)
- Characteristics: Nation-state adoption, ETF launches
- Key events: El Salvador, Bitcoin ATH $69k

**Regime 6: Macro Bear Market** (2021-12-01 to 2022-11-30)
- Characteristics: Fed tightening, major collapses
- Key events: Luna crash, FTX bankruptcy

**Regime 7: ETF Anticipation** (2022-12-01 to present)
- Characteristics: Institutional flows, halving cycle
- Key events: Spot ETF approvals, 2024 halving

### Format
```csv
start_date,end_date,regime_id,regime_name,description
2017-09-01,2018-01-31,1,Retail Mania 2017,FOMO-driven retail bull run
2018-02-01,2019-03-31,2,Crypto Winter,Bear market and capitulation
...
```

### Deliverable
- File: `bitcoin_regimes.csv`
- Columns: start_date, end_date, regime_id, regime_name, description
- 7 regimes covering 2017-present

### Validation Checklist
- [ ] Exactly 7 regimes
- [ ] No date gaps between regimes
- [ ] Dates align with major market events
- [ ] Each regime has clear description

---

## End of Week 1 Deliverables

You should have these 3 files:
1. `bitcoin_ohlcv_hourly.csv` (~60k+ rows)
2. `bitcoin_news_events.csv` (50+ events)
3. `bitcoin_regimes.csv` (7 regimes)

Store all files in a `data/` folder for easy access in subsequent weeks.

---

## Notes for Claude Code

When working on these tasks:
- Prioritize data quality over quantity
- Check for missing data and handle appropriately
- Use ISO 8601 date formats (YYYY-MM-DD)
- Document any data cleaning decisions
- Save raw data separately from cleaned data
