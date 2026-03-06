"""
llm_prompts.py
--------------
Task 7: Prompt templates and data formatting for LLM price prediction.
"""

import pandas as pd
import numpy as np

# ── Prompt template ───────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """You are a Bitcoin price analyst. Based on the data below, predict whether Bitcoin price will go UP or DOWN in the next 24 hours.

Recent 7-day Bitcoin data:
{price_data}

Recent news (if any):
{news_events}

Provide your prediction in this exact format:
PREDICTION: [UP/DOWN]
CONFIDENCE: [0-100]
REASONING: [Brief 2-3 sentence explanation]

Focus on:
- Price momentum and trends
- Volume patterns
- Any significant events
- Technical levels

Keep reasoning concise and actionable."""


# ── Data formatting ───────────────────────────────────────────────────────────

def format_price_data(df_7days: pd.DataFrame) -> str:
    """
    Convert 7 days of OHLCV data into a token-efficient LLM-readable summary.
    Expects columns: open, high, low, close, volume.
    """
    if df_7days.empty:
        return "No price data available."

    start_price = float(df_7days["close"].iloc[0])
    end_price   = float(df_7days["close"].iloc[-1])
    high        = float(df_7days["high"].max())
    low         = float(df_7days["low"].min())
    ret_7d      = (end_price - start_price) / start_price * 100

    # Volatility: std of hourly log-returns
    log_rets = np.log(df_7days["close"] / df_7days["close"].shift(1)).dropna()
    volatility = float(log_rets.std() * 100)

    # Volume trend: compare first half vs second half
    mid = len(df_7days) // 2
    vol_first  = df_7days["volume"].iloc[:mid].mean()
    vol_second = df_7days["volume"].iloc[mid:].mean()
    vol_change = (vol_second - vol_first) / vol_first * 100 if vol_first > 0 else 0
    vol_trend  = f"{'Increasing' if vol_change > 5 else 'Decreasing' if vol_change < -5 else 'Stable'} ({vol_change:+.1f}%)"

    # Simple trend description
    if ret_7d > 5:
        trend = "Strong uptrend"
    elif ret_7d > 1:
        trend = "Mild uptrend"
    elif ret_7d < -5:
        trend = "Strong downtrend"
    elif ret_7d < -1:
        trend = "Mild downtrend"
    else:
        trend = "Sideways / consolidation"

    # Last 24h move
    last_24h = df_7days["close"].iloc[-24:] if len(df_7days) >= 24 else df_7days["close"]
    ret_24h = (float(last_24h.iloc[-1]) - float(last_24h.iloc[0])) / float(last_24h.iloc[0]) * 100

    lines = [
        f"Last 7 days summary:",
        f"- Start price : ${start_price:,.0f}",
        f"- End price   : ${end_price:,.0f}",
        f"- 7-day high  : ${high:,.0f}",
        f"- 7-day low   : ${low:,.0f}",
        f"- 7-day return: {ret_7d:+.2f}%",
        f"- 24h return  : {ret_24h:+.2f}%",
        f"- Hourly vol  : {volatility:.2f}%",
        f"- Volume trend: {vol_trend}",
        f"- Price trend : {trend}",
    ]
    return "\n".join(lines)


def format_news_events(news_df: pd.DataFrame, prediction_date: pd.Timestamp) -> str:
    """
    Return news events from the 7 days before prediction_date as a formatted string.
    Expects columns: date, headline, category.
    """
    if news_df is None or news_df.empty:
        return "No significant news in the last 7 days."

    cutoff_start = prediction_date - pd.Timedelta(days=7)
    # Normalise date column
    dates = pd.to_datetime(news_df["date"]).dt.tz_localize(None)
    pred_date_naive = prediction_date.tz_localize(None) if prediction_date.tzinfo else prediction_date

    mask = (dates >= cutoff_start.tz_localize(None) if cutoff_start.tzinfo else cutoff_start) & \
           (dates <= pred_date_naive)
    recent = news_df[mask].copy()

    if recent.empty:
        return "No significant news in the last 7 days."

    lines = ["Recent events:"]
    for _, row in recent.iterrows():
        date_str = pd.to_datetime(row["date"]).strftime("%b %d")
        lines.append(f"- {date_str}: {row['headline']}")
    return "\n".join(lines)


# ── Response parsing ──────────────────────────────────────────────────────────

def parse_llm_response(text: str) -> dict:
    """
    Parse structured LLM response into a dict with keys:
      direction  : 'UP' or 'DOWN'
      confidence : int 0-100
      reasoning  : str
    Returns None values on parse failure.
    """
    result = {"direction": None, "confidence": None, "reasoning": None}

    for line in text.strip().splitlines():
        line = line.strip()
        if line.upper().startswith("PREDICTION:"):
            val = line.split(":", 1)[1].strip().upper()
            if "UP" in val:
                result["direction"] = "UP"
            elif "DOWN" in val:
                result["direction"] = "DOWN"
        elif line.upper().startswith("CONFIDENCE:"):
            val = line.split(":", 1)[1].strip().replace("%", "")
            try:
                result["confidence"] = int(float(val))
            except ValueError:
                pass
        elif line.upper().startswith("REASONING:"):
            result["reasoning"] = line.split(":", 1)[1].strip()

    return result
