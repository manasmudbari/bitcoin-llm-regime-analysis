"""
llm_no_memory.py
----------------
Task 8: Run GPT-4 predictions on the 2024 test set (no regime memory).

Samples 1 prediction per day for 2023-01-01 to 2024-12-31 (~730 predictions).
Results are saved incrementally so the script can be resumed if interrupted.

Run:
    source ~/.zshenv && python llm_no_memory.py

Cost estimate: ~$0.03-0.04 per prediction × 730 ≈ $22-29 USD
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

from llm_prompts import (
    PROMPT_TEMPLATE,
    format_news_events,
    format_price_data,
    parse_llm_response,
)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL          = "gpt-4o-mini"   # cheaper + faster; swap to "gpt-4o" for full quality
TEST_START     = "2023-01-01"
TEST_END       = "2024-12-31"
LOOKBACK_HOURS = 168             # 7 days of hourly data fed to the LLM
SAMPLE_HOUR    = 0               # use midnight UTC sample for each day
RATE_LIMIT_S   = 1.0             # seconds between API calls

DATA_DIR    = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

OHLCV_PATH   = DATA_DIR / "bitcoin_ohlcv_hourly.csv"
NEWS_PATH    = DATA_DIR / "bitcoin_news_events.csv"
OUTPUT_CSV   = RESULTS_DIR / "llm_no_memory_predictions.csv"

# ── OpenAI client ─────────────────────────────────────────────────────────────
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data():
    df = pd.read_csv(OHLCV_PATH, parse_dates=["timestamp"], index_col="timestamp")
    df.sort_index(inplace=True)
    news_df = pd.read_csv(NEWS_PATH, parse_dates=["date"])
    return df, news_df


def get_actual_direction(df: pd.DataFrame, ts: pd.Timestamp) -> str | None:
    """Return 'UP' or 'DOWN' based on close price 24 h after ts."""
    future_ts = ts + pd.Timedelta(hours=24)
    # Find nearest available timestamp
    try:
        current_close = df.loc[ts, "close"]
    except KeyError:
        idx = df.index.get_indexer([ts], method="nearest")[0]
        current_close = df.iloc[idx]["close"]

    future_candidates = df.loc[df.index >= future_ts]
    if future_candidates.empty:
        return None
    future_close = future_candidates.iloc[0]["close"]
    return "UP" if future_close > current_close else "DOWN"


# ── API call ──────────────────────────────────────────────────────────────────

def call_openai(prompt: str, retries: int = 3) -> str | None:
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0,
            )
            return response.choices[0].message.content
        except Exception as e:
            wait = 2 ** attempt * 5
            print(f"  API error (attempt {attempt+1}/{retries}): {e} — retrying in {wait}s")
            time.sleep(wait)
    return None


# ── Single prediction ─────────────────────────────────────────────────────────

def predict_single(df: pd.DataFrame, news_df: pd.DataFrame, ts: pd.Timestamp) -> dict:
    # Get 7-day lookback window ending at ts
    window_start = ts - pd.Timedelta(hours=LOOKBACK_HOURS)
    price_window = df.loc[(df.index >= window_start) & (df.index <= ts)]

    price_str = format_price_data(price_window)
    news_str  = format_news_events(news_df, ts)

    prompt = PROMPT_TEMPLATE.format(price_data=price_str, news_events=news_str)

    raw_response = call_openai(prompt)
    if raw_response is None:
        return {
            "timestamp": ts.isoformat(),
            "prediction": None,
            "confidence": None,
            "reasoning": None,
            "actual": get_actual_direction(df, ts),
            "correct": None,
            "raw_response": None,
            "error": "API call failed",
        }

    parsed = parse_llm_response(raw_response)
    actual = get_actual_direction(df, ts)

    return {
        "timestamp": ts.isoformat(),
        "prediction": parsed["direction"],
        "confidence": parsed["confidence"],
        "reasoning": parsed["reasoning"],
        "actual": actual,
        "correct": (parsed["direction"] == actual) if parsed["direction"] and actual else None,
        "raw_response": raw_response,
        "error": None,
    }


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    print("Loading data …")
    df, news_df = load_data()

    # Build list of daily sample timestamps (midnight UTC each day in test range)
    test_dates = pd.date_range(start=TEST_START, end=TEST_END, freq="D", tz="UTC")
    # Snap to actual available timestamps (nearest hour)
    available = set(df.index)
    sample_timestamps = []
    for d in test_dates:
        ts = d.replace(hour=SAMPLE_HOUR)
        if ts in available:
            sample_timestamps.append(ts)
        else:
            # Find nearest timestamp on that day
            day_data = df.loc[d.date().isoformat() : d.date().isoformat()]
            if not day_data.empty:
                sample_timestamps.append(day_data.index[0])

    print(f"Total predictions to make: {len(sample_timestamps)}")

    # Load already-completed predictions to support resuming
    completed = set()
    existing_rows = []
    if OUTPUT_CSV.exists():
        existing_df = pd.read_csv(OUTPUT_CSV)
        completed = set(existing_df["timestamp"].tolist())
        existing_rows = existing_df.to_dict("records")
        print(f"Resuming — {len(completed)} predictions already done.")

    remaining = [ts for ts in sample_timestamps if ts.isoformat() not in completed]
    print(f"Remaining: {len(remaining)}\n")

    results = list(existing_rows)

    for ts in tqdm(remaining, desc="LLM predictions"):
        row = predict_single(df, news_df, ts)
        results.append(row)

        # Save incrementally after every prediction
        pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)

        time.sleep(RATE_LIMIT_S)

    # Final summary
    results_df = pd.DataFrame(results)
    valid = results_df.dropna(subset=["correct"])
    accuracy = valid["correct"].mean()
    errors   = results_df["error"].notna().sum()

    print(f"\nDone.")
    print(f"  Total predictions : {len(results_df)}")
    print(f"  Valid predictions : {len(valid)}")
    print(f"  Errors            : {errors}")
    print(f"  Accuracy          : {accuracy:.4f}")
    print(f"  Results saved → {OUTPUT_CSV}")

    # Rough cost estimate (gpt-4o-mini: $0.00015/1K input, $0.0006/1K output)
    est_cost = len(results_df) * (800 * 0.00015 / 1000 + 200 * 0.0006 / 1000)
    print(f"  Estimated API cost: ~${est_cost:.2f} USD")


if __name__ == "__main__":
    main()
