"""
llm_with_memory.py
------------------
Week 4: Run GPT predictions with each of the 4 memory types.

Memory variants:
  1. regime     — current + analogous regime context
  2. news       — weighted recent + seasonal news
  3. similarity — top-K cosine-similar historical windows
  4. relative   — rolling self-feedback from past predictions

Each variant runs independently on the same 731 daily timestamps used in
Week 3 (2023-01-01 to 2024-12-31), enabling direct comparison.

Reproducibility:
  - temperature=0 for all API calls
  - Model pinned to MODEL constant below
  - Random seed: numpy/random fixed in each memory module
  - Full prompt (including injected memory) saved per prediction
  - Results saved incrementally — script is resumable

Run:
    source ~/.zshenv && python llm_with_memory.py
    source ~/.zshenv && python llm_with_memory.py --memory regime
    source ~/.zshenv && python llm_with_memory.py --memory all
"""

import argparse
import json
import os
import time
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
from memory import regime_memory, news_memory, similarity_memory, relative_memory

# ── Config ────────────────────────────────────────────────────────────────────
MODEL          = "gpt-4o-mini"   # pin exact model for reproducibility
TEST_START     = "2023-01-01"
TEST_END       = "2024-12-31"
LOOKBACK_HOURS = 168
SAMPLE_HOUR    = 0
RATE_LIMIT_S   = 1.0

DATA_DIR    = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

OHLCV_PATH = DATA_DIR / "bitcoin_ohlcv_hourly.csv"
NEWS_PATH  = DATA_DIR / "bitcoin_news_events.csv"

MEMORY_TYPES = ["regime", "news", "similarity", "relative"]

# Extended prompt template that includes a memory block
MEMORY_PROMPT_TEMPLATE = """\
You are a Bitcoin price analyst. Based on the data and memory context below, \
predict whether Bitcoin price will go UP or DOWN in the next 24 hours.

Recent 7-day Bitcoin data:
{price_data}

Recent news (if any):
{news_events}

{memory_block}

Provide your prediction in this exact format:
PREDICTION: [UP/DOWN]
CONFIDENCE: [0-100]
REASONING: [Brief 2-3 sentence explanation]

Focus on:
- Price momentum and trends
- Volume patterns
- Any significant events
- How the memory context above changes your assessment

Keep reasoning concise and actionable.\
"""

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data():
    df = pd.read_csv(OHLCV_PATH, parse_dates=["timestamp"], index_col="timestamp")
    df.sort_index(inplace=True)
    news_df = pd.read_csv(NEWS_PATH, parse_dates=["date"])
    return df, news_df


def get_sample_timestamps(df: pd.DataFrame) -> list:
    test_dates = pd.date_range(start=TEST_START, end=TEST_END, freq="D", tz="UTC")
    timestamps = []
    for d in test_dates:
        ts = d.replace(hour=SAMPLE_HOUR)
        if ts in df.index:
            timestamps.append(ts)
        else:
            day_data = df[d.date().isoformat() : d.date().isoformat()]
            if not day_data.empty:
                timestamps.append(day_data.index[0])
    return timestamps


def get_actual_direction(df: pd.DataFrame, ts: pd.Timestamp) -> str | None:
    future_ts = ts + pd.Timedelta(hours=24)
    try:
        current_close = df.loc[ts, "close"]
    except KeyError:
        idx = df.index.get_indexer([ts], method="nearest")[0]
        current_close = df.iloc[idx]["close"]
    future = df[df.index >= future_ts]
    if future.empty:
        return None
    return "UP" if future.iloc[0]["close"] > current_close else "DOWN"


# ── API call ──────────────────────────────────────────────────────────────────

def call_openai(prompt: str, retries: int = 3) -> str | None:
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=350,
                temperature=0,   # deterministic output
            )
            return response.choices[0].message.content
        except Exception as e:
            wait = 2 ** attempt * 5
            print(f"  API error (attempt {attempt+1}/{retries}): {e} — retrying in {wait}s")
            time.sleep(wait)
    return None


# ── Single prediction ─────────────────────────────────────────────────────────

def predict_single(
    df: pd.DataFrame,
    news_df: pd.DataFrame,
    ts: pd.Timestamp,
    memory_type: str,
    relative_history: list,
) -> dict:
    window_start = ts - pd.Timedelta(hours=LOOKBACK_HOURS)
    price_window = df[(df.index >= window_start) & (df.index <= ts)]

    price_str = format_price_data(price_window)
    news_str  = format_news_events(news_df, ts)

    # Build memory block for this variant
    if memory_type == "regime":
        memory_block = regime_memory.build_memory(ts)
    elif memory_type == "news":
        memory_block = news_memory.build_memory(ts)
    elif memory_type == "similarity":
        memory_block = similarity_memory.build_memory(ts, df=df)
    elif memory_type == "relative":
        memory_block = relative_memory.build_memory(ts, history=relative_history)
    else:
        memory_block = ""

    prompt = MEMORY_PROMPT_TEMPLATE.format(
        price_data=price_str,
        news_events=news_str,
        memory_block=memory_block,
    )

    raw_response = call_openai(prompt)
    parsed  = parse_llm_response(raw_response) if raw_response else {"direction": None, "confidence": None, "reasoning": None}
    actual  = get_actual_direction(df, ts)
    correct = (parsed["direction"] == actual) if parsed["direction"] and actual else None

    record = {
        "timestamp"    : ts.isoformat(),
        "memory_type"  : memory_type,
        "prediction"   : parsed["direction"],
        "confidence"   : parsed["confidence"],
        "reasoning"    : parsed["reasoning"],
        "actual"       : actual,
        "correct"      : correct,
        "memory_context": memory_block,   # log verbatim for reproducibility
        "raw_response" : raw_response,
        "error"        : None if raw_response else "API call failed",
    }

    # Update relative memory history with this prediction's outcome
    if memory_type == "relative":
        relative_memory.update_history(relative_history, {
            "timestamp" : ts.isoformat(),
            "prediction": parsed["direction"],
            "actual"    : actual,
            "correct"   : correct,
            "confidence": parsed["confidence"],
        })

    return record


# ── Per-variant runner ────────────────────────────────────────────────────────

def run_variant(memory_type: str, df: pd.DataFrame, news_df: pd.DataFrame,
                sample_timestamps: list):
    output_csv = RESULTS_DIR / f"llm_{memory_type}_memory_predictions.csv"

    # Load completed predictions for resume support
    completed = set()
    existing_rows = []
    if output_csv.exists():
        existing_df = pd.read_csv(output_csv)
        completed = set(existing_df["timestamp"].tolist())
        existing_rows = existing_df.to_dict("records")
        print(f"  [{memory_type}] Resuming — {len(completed)} already done.")

    remaining = [ts for ts in sample_timestamps if ts.isoformat() not in completed]
    print(f"  [{memory_type}] Remaining: {len(remaining)}")

    results = list(existing_rows)

    # Relative memory needs a rolling history rebuilt from existing results
    relative_history = []
    if memory_type == "relative" and existing_rows:
        for row in existing_rows:
            if row.get("correct") is not None:
                relative_memory.update_history(relative_history, {
                    "timestamp" : row["timestamp"],
                    "prediction": row.get("prediction"),
                    "actual"    : row.get("actual"),
                    "correct"   : row.get("correct"),
                    "confidence": row.get("confidence"),
                })

    for ts in tqdm(remaining, desc=f"[{memory_type}]"):
        row = predict_single(df, news_df, ts, memory_type, relative_history)
        results.append(row)
        pd.DataFrame(results).to_csv(output_csv, index=False)
        time.sleep(RATE_LIMIT_S)

    valid    = [r for r in results if r.get("correct") is not None]
    accuracy = sum(r["correct"] for r in valid) / len(valid) if valid else 0
    errors   = sum(1 for r in results if r.get("error"))

    print(f"  [{memory_type}] Done — accuracy={accuracy:.4f}  errors={errors}")
    return output_csv


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--memory", default="all",
        choices=MEMORY_TYPES + ["all"],
        help="Which memory type to run (default: all)",
    )
    args = parser.parse_args()

    variants = MEMORY_TYPES if args.memory == "all" else [args.memory]

    print("Loading data …")
    df, news_df = load_data()
    sample_timestamps = get_sample_timestamps(df)
    print(f"Sample timestamps: {len(sample_timestamps)}")
    print(f"Running memory variants: {variants}\n")

    summary = {}
    for memory_type in variants:
        print(f"\n{'='*55}")
        print(f"Memory type: {memory_type.upper()}")
        print(f"{'='*55}")
        output_csv = run_variant(memory_type, df, news_df, sample_timestamps)

        # Quick summary stats
        result_df = pd.read_csv(output_csv)
        valid = result_df.dropna(subset=["correct"])
        acc = float(valid["correct"].mean()) if len(valid) > 0 else 0
        summary[memory_type] = {
            "accuracy"        : round(acc, 4),
            "total_predictions": len(result_df),
            "valid_predictions": len(valid),
            "output_file"     : str(output_csv),
        }

    print(f"\n{'='*55}")
    print("SUMMARY")
    print(f"{'='*55}")
    for mt, s in summary.items():
        print(f"  {mt:12s}: accuracy={s['accuracy']:.4f}  ({s['valid_predictions']} valid predictions)")

    # Estimate cost (gpt-4o-mini)
    total_calls = sum(s["total_predictions"] for s in summary.values())
    est_cost = total_calls * (900 * 0.00015 / 1000 + 300 * 0.0006 / 1000)
    print(f"\n  Total API calls : {total_calls}")
    print(f"  Estimated cost  : ~${est_cost:.2f} USD")

    with open(RESULTS_DIR / "llm_memory_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary saved → {RESULTS_DIR / 'llm_memory_summary.json'}")


if __name__ == "__main__":
    main()
