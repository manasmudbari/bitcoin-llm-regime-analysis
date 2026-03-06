"""
memory/news_memory.py
---------------------
Memory Type 2: News Memory

Goes beyond the 7-day news window used in the no-memory baseline.
Injects:
  1. Recent news (last 7 days) — same as baseline
  2. High-impact historical news from the same calendar period in prior years
  3. Category-weighted importance scores

Reproducibility notes:
- Fully deterministic
- Impact weights are fixed constants documented below
- All injected headlines are logged verbatim in prediction output
- Source: data/bitcoin_news_events.csv
"""

import pandas as pd
from pathlib import Path

NEWS_PATH = Path("data/bitcoin_news_events.csv")

# Fixed impact weights by category (higher = more market-moving historically)
# Documented here for paper reproducibility
CATEGORY_WEIGHTS = {
    "regulatory" : 1.0,   # SEC rulings, ETF decisions, country bans — highest impact
    "exchange"   : 0.9,   # Hacks, bankruptcies, launches
    "macro"      : 0.85,  # Fed decisions, inflation data
    "adoption"   : 0.8,   # Corporate/institutional/sovereign adoption
    "protocol"   : 0.75,  # Halvings, forks, upgrades
    "market"     : 0.6,   # Price milestones, ATHs
    "other"      : 0.4,
}

# How many days back to look for recent news
RECENT_WINDOW_DAYS = 7

# How many prior-year seasonal events to surface
MAX_SEASONAL_EVENTS = 3


def _load_news() -> pd.DataFrame:
    df = pd.read_csv(NEWS_PATH, parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df["weight"] = df["category"].str.lower().map(CATEGORY_WEIGHTS).fillna(0.4)
    return df.sort_values("date")


def _recent_news(news_df: pd.DataFrame, ts: pd.Timestamp) -> pd.DataFrame:
    ts_naive = ts.tz_localize(None) if ts.tzinfo else ts
    cutoff = ts_naive - pd.Timedelta(days=RECENT_WINDOW_DAYS)
    mask = (news_df["date"] >= cutoff) & (news_df["date"] <= ts_naive)
    return news_df[mask].sort_values("weight", ascending=False)


def _seasonal_news(news_df: pd.DataFrame, ts: pd.Timestamp) -> pd.DataFrame:
    """
    Find high-impact news from the same ±14-day calendar window in prior years.
    Useful for surfacing halving cycles, seasonal patterns, annual regulatory events.
    """
    ts_naive = ts.tz_localize(None) if ts.tzinfo else ts
    month, day = ts_naive.month, ts_naive.day

    def same_period(d):
        # Check if d falls within ±14 days of the same calendar date in a prior year
        if d.year >= ts_naive.year:
            return False
        try:
            same_day = pd.Timestamp(year=d.year, month=month, day=day)
            return abs((d - same_day).days) <= 14
        except ValueError:
            return False

    seasonal = news_df[news_df["date"].apply(same_period)].copy()
    return seasonal.nlargest(MAX_SEASONAL_EVENTS, "weight")


def build_memory(ts: pd.Timestamp, **kwargs) -> str:
    """
    Build news memory string for injection into the LLM prompt.

    Parameters
    ----------
    ts : prediction timestamp

    Returns
    -------
    str : formatted memory block
    """
    news_df = _load_news()

    recent   = _recent_news(news_df, ts)
    seasonal = _seasonal_news(news_df, ts)

    lines = ["── News Memory ────────────────────────────────────────────"]

    # Recent news (last 7 days)
    if recent.empty:
        lines.append("Recent news (last 7 days): None on record.")
    else:
        lines.append("Recent news (last 7 days, ranked by impact):")
        for _, row in recent.iterrows():
            tag = f"[{row['category'].upper()}]" if pd.notna(row.get("category")) else ""
            lines.append(f"  {row['date'].strftime('%b %d %Y')} {tag} {row['headline']}")

    # Seasonal / prior-year context
    if not seasonal.empty:
        lines.append("")
        lines.append("High-impact events in this calendar period (prior years):")
        for _, row in seasonal.iterrows():
            tag = f"[{row['category'].upper()}]" if pd.notna(row.get("category")) else ""
            lines.append(f"  {row['date'].strftime('%b %d %Y')} {tag} {row['headline']}")

    lines.append("───────────────────────────────────────────────────────────")
    return "\n".join(lines)
