"""
regime_detection.py
-------------------
Task 13: Regime change detection prompt, data preparation, and response parsing.

Used by test_regime_detection.py and compare_detection_methods.py.

Reproducibility:
  - temperature=0, model pinned to MODEL constant
  - All prompts and raw responses logged verbatim
  - 30-day lookback window, fixed constants documented below
"""

import os
import re
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from openai import OpenAI

# ── Config ────────────────────────────────────────────────────────────────────
MODEL          = "gpt-4o-mini"
LOOKBACK_DAYS  = 30
RATE_LIMIT_S   = 1.0

DATA_DIR     = Path("data")
OHLCV_PATH   = DATA_DIR / "bitcoin_ohlcv_hourly.csv"
NEWS_PATH    = DATA_DIR / "bitcoin_news_events.csv"
REGIMES_PATH = DATA_DIR / "bitcoin_regimes.csv"

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# ── Regime detection prompt ───────────────────────────────────────────────────

REGIME_DETECTION_PROMPT = """\
You are analyzing Bitcoin market dynamics to detect regime changes.

CURRENT CONTEXT:
Current believed regime: {current_regime_name}
Regime started: {regime_start_date}
Days since regime start: {days_elapsed}

RECENT {lookback_days}-DAY PRICE BEHAVIOR:
{price_summary}

RECENT NEWS AND EVENTS:
{recent_events}

REGIME CHARACTERISTICS (Expected behavior if regime is intact):
{expected_characteristics}

Your task: Determine if the market has transitioned to a NEW regime, or if the current regime is still intact.

Consider:
1. Has price behavior diverged significantly from regime norms?
2. Have fundamentals changed (regulatory, adoption, macro)?
3. Is the volatility pattern different from the regime baseline?
4. Have market correlations shifted?
5. Are there early warning signs of a regime change?

Provide your assessment in this EXACT format (no extra text):
REGIME_STATUS: [INTACT/TRANSITIONING/NEW_REGIME]
CONFIDENCE: [0-100]
DETECTED_REGIME: [If NEW_REGIME, give it a short descriptive name; otherwise write N/A]
TRANSITION_DATE: [Best estimate of when transition occurred, YYYY-MM-DD; if INTACT write N/A]
EVIDENCE:
- [Point 1]
- [Point 2]
- [Point 3]
NEW_CHARACTERISTICS: [If NEW_REGIME, 1-2 sentences describing key characteristics; otherwise N/A]\
"""

# ── Data helpers ──────────────────────────────────────────────────────────────

def load_data():
    df = pd.read_csv(OHLCV_PATH, parse_dates=["timestamp"], index_col="timestamp")
    df.sort_index(inplace=True)
    news_df = pd.read_csv(NEWS_PATH, parse_dates=["date"])
    news_df["date"] = pd.to_datetime(news_df["date"]).dt.tz_localize(None)
    regimes_df = pd.read_csv(REGIMES_PATH, parse_dates=["start_date", "end_date"])
    return df, news_df, regimes_df


def get_regime_at_date(ts: pd.Timestamp, regimes_df: pd.DataFrame) -> dict | None:
    ts_naive = ts.tz_localize(None) if ts.tzinfo else ts
    for _, row in regimes_df.iterrows():
        if row["start_date"] <= ts_naive <= row["end_date"]:
            return row.to_dict()
    return None


def format_price_summary(df: pd.DataFrame, test_date: pd.Timestamp,
                          lookback_days: int = LOOKBACK_DAYS) -> str:
    ts_naive = test_date.tz_localize(None) if test_date.tzinfo else test_date
    start    = ts_naive - timedelta(days=lookback_days)

    window = df[(df.index.tz_localize(None) if df.index.tzinfo else df.index) >= start]
    window = window[
        (window.index.tz_localize(None) if window.index.tzinfo else window.index) <= ts_naive
    ]

    if len(window) < 2:
        return "Insufficient price data for this period."

    close  = window["close"]
    volume = window["volume"]

    ret_total = (close.iloc[-1] - close.iloc[0]) / close.iloc[0] * 100
    high      = close.max()
    low       = close.min()
    log_rets  = np.log(close / close.shift(1)).dropna()
    vol_daily = float(log_rets.std() * np.sqrt(24) * 100)   # daily vol from hourly

    mid = len(volume) // 2
    vol_trend = "Increasing" if volume.iloc[mid:].mean() > volume.iloc[:mid].mean() else "Decreasing"

    ret_7d = (close.iloc[-1] - close.iloc[-min(168, len(close))]) / close.iloc[-min(168, len(close))] * 100

    # Simple trend via linear regression slope
    x = np.arange(len(close))
    slope = np.polyfit(x, close.values, 1)[0]
    trend = "Upward" if slope > 0 else "Downward"

    lines = [
        f"{lookback_days}-day performance:",
        f"- Total return     : {ret_total:+.1f}%",
        f"- Last 7-day return: {ret_7d:+.1f}%",
        f"- Period high      : ${high:,.0f}",
        f"- Period low       : ${low:,.0f}",
        f"- Current price    : ${close.iloc[-1]:,.0f}",
        f"- Daily volatility : {vol_daily:.2f}%",
        f"- Price trend      : {trend}",
        f"- Volume trend     : {vol_trend}",
    ]
    return "\n".join(lines)


def format_recent_news(news_df: pd.DataFrame, test_date: pd.Timestamp,
                       lookback_days: int = LOOKBACK_DAYS) -> str:
    ts_naive = test_date.tz_localize(None) if test_date.tzinfo else test_date
    start    = ts_naive - timedelta(days=lookback_days)
    mask     = (news_df["date"] >= start) & (news_df["date"] <= ts_naive)
    recent   = news_df[mask].sort_values("date")

    if recent.empty:
        return "No major news events recorded in this period."

    lines = []
    for _, row in recent.iterrows():
        lines.append(f"- {row['date'].strftime('%Y-%m-%d')} [{row.get('category','').upper()}]: {row['headline']}")
    return "\n".join(lines)


def prepare_detection_context(test_date: pd.Timestamp, current_regime: dict,
                               df: pd.DataFrame, news_df: pd.DataFrame) -> dict:
    ts_naive = test_date.tz_localize(None) if test_date.tzinfo else test_date
    regime_start = pd.Timestamp(current_regime["start_date"])
    days_elapsed = (ts_naive - regime_start).days

    return {
        "test_date"             : ts_naive,
        "current_regime_name"   : current_regime["regime_name"],
        "regime_start_date"     : regime_start.strftime("%Y-%m-%d"),
        "days_elapsed"          : days_elapsed,
        "lookback_days"         : LOOKBACK_DAYS,
        "price_summary"         : format_price_summary(df, ts_naive),
        "recent_events"         : format_recent_news(news_df, ts_naive),
        "expected_characteristics": current_regime["description"],
    }


# ── LLM call ──────────────────────────────────────────────────────────────────

def call_openai(prompt: str, retries: int = 3) -> str | None:
    import time
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0,
            )
            return response.choices[0].message.content
        except Exception as e:
            wait = 2 ** attempt * 5
            print(f"  API error (attempt {attempt+1}): {e} — retrying in {wait}s")
            time.sleep(wait)
    return None


# ── Response parsing ──────────────────────────────────────────────────────────

def parse_detection_response(text: str) -> dict:
    """
    Parse structured LLM regime detection response.
    Returns dict with keys: regime_status, confidence, detected_regime,
    transition_date, evidence, new_characteristics.
    """
    result = {
        "regime_status"      : None,
        "confidence"         : None,
        "detected_regime"    : None,
        "transition_date"    : None,
        "evidence"           : [],
        "new_characteristics": None,
    }

    if not text:
        return result

    lines = text.strip().splitlines()
    evidence_mode = False

    for line in lines:
        line = line.strip()
        upper = line.upper()

        if upper.startswith("REGIME_STATUS:"):
            val = line.split(":", 1)[1].strip().upper()
            for status in ["NEW_REGIME", "TRANSITIONING", "INTACT"]:
                if status in val:
                    result["regime_status"] = status
                    break

        elif upper.startswith("CONFIDENCE:"):
            val = line.split(":", 1)[1].strip().replace("%", "")
            try:
                result["confidence"] = int(float(val))
            except ValueError:
                pass

        elif upper.startswith("DETECTED_REGIME:"):
            val = line.split(":", 1)[1].strip()
            result["detected_regime"] = None if val.upper() == "N/A" else val

        elif upper.startswith("TRANSITION_DATE:"):
            val = line.split(":", 1)[1].strip()
            if val.upper() != "N/A":
                # Try to extract a YYYY-MM-DD date
                match = re.search(r"\d{4}-\d{2}-\d{2}", val)
                if match:
                    result["transition_date"] = match.group()

        elif upper.startswith("EVIDENCE:"):
            evidence_mode = True

        elif upper.startswith("NEW_CHARACTERISTICS:"):
            evidence_mode = False
            val = line.split(":", 1)[1].strip()
            result["new_characteristics"] = None if val.upper() == "N/A" else val

        elif evidence_mode and line.startswith("-"):
            result["evidence"].append(line[1:].strip())

    return result


# ── Main detection function ───────────────────────────────────────────────────

def detect_regime_change(context: dict) -> dict:
    """
    Run LLM regime detection for a given context dict.
    Returns parsed detection result with raw_response attached.
    """
    prompt = REGIME_DETECTION_PROMPT.format(**context)
    raw    = call_openai(prompt)
    parsed = parse_detection_response(raw)
    parsed["raw_response"] = raw
    parsed["prompt"]       = prompt
    return parsed
