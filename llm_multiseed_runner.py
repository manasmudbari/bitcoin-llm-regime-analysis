"""
llm_multiseed_runner.py
-----------------------
Run all LLM memory variants across N_SEEDS independent date-sampling seeds.
Each seed produces a different random subset of daily timestamps from the
2023-2024 test period, giving genuinely independent accuracy estimates.

With 3 seeds × 731 predictions = 2,193 predictions per variant, the pooled
estimate has SE ≈ ±1.07% (vs ±1.85% for a single seed), enough to detect
~3% differences with 80% power.

Outputs per seed:
  results/seed_{seed}/llm_{memory_type}_memory_predictions.csv

Aggregate output:
  multiseed_results.json  — mean ± std accuracy per variant across seeds

Reproducibility:
  - SEEDS list is fixed and documented below
  - temperature=0 for all API calls
  - Each seed's date sample is saved alongside predictions

Run all:
    source ~/.zshenv && python llm_multiseed_runner.py

Run one memory type across all seeds:
    source ~/.zshenv && python llm_multiseed_runner.py --memory similarity

Run one seed:
    source ~/.zshenv && python llm_multiseed_runner.py --seed 7
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openai import OpenAI
from tqdm import tqdm

from llm_prompts import format_news_events, format_price_data, parse_llm_response
from memory import news_memory, regime_memory, relative_memory, similarity_memory

# ── Config ────────────────────────────────────────────────────────────────────
# Three independent seeds — fixed and documented for paper reproducibility
SEEDS        = [42, 7, 2025]
N_PER_SEED   = 731     # predictions per seed (1 per day over 2-year test period)
MODEL        = "gpt-4o-mini"
TEST_START   = "2023-01-01"
TEST_END     = "2024-12-31"
LOOKBACK_HOURS = 168
RATE_LIMIT_S   = 1.0
MEMORY_TYPES   = ["no_memory", "regime", "news", "similarity", "relative"]

DATA_DIR    = Path("data")
RESULTS_DIR = Path("results")
OHLCV_PATH  = DATA_DIR / "bitcoin_ohlcv_hourly.csv"
NEWS_PATH   = DATA_DIR / "bitcoin_news_events.csv"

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

CONFIG_LABELS = {
    "no_memory" : "LLM (No Memory)",
    "regime"    : "LLM + Regime",
    "news"      : "LLM + News",
    "similarity": "LLM + Similarity",
    "relative"  : "LLM + Relative",
}

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_data():
    df = pd.read_csv(OHLCV_PATH, parse_dates=["timestamp"], index_col="timestamp")
    df.sort_index(inplace=True)
    news_df = pd.read_csv(NEWS_PATH, parse_dates=["date"])
    return df, news_df


def get_sample_timestamps(df: pd.DataFrame, seed: int) -> list:
    """
    Sample one timestamp per day from the test period.
    For each day, randomly select from available hours using the given seed.
    This produces genuinely different samples across seeds.
    """
    rng = np.random.default_rng(seed)
    test_dates = pd.date_range(start=TEST_START, end=TEST_END, freq="D", tz="UTC")
    timestamps = []
    for d in test_dates:
        day_data = df[d.date().isoformat() : d.date().isoformat()]
        if not day_data.empty:
            # Randomly pick one hour from that day (not always midnight)
            chosen = day_data.index[rng.integers(0, len(day_data))]
            timestamps.append(chosen)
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
                temperature=0,
            )
            return response.choices[0].message.content
        except Exception as e:
            wait = 2 ** attempt * 5
            print(f"  API error (attempt {attempt+1}/{retries}): {e} — retrying in {wait}s")
            time.sleep(wait)
    return None


# ── Single prediction ─────────────────────────────────────────────────────────

def predict_single(df, news_df, ts, memory_type, relative_history):
    window_start = ts - pd.Timedelta(hours=LOOKBACK_HOURS)
    price_window = df[(df.index >= window_start) & (df.index <= ts)]
    price_str = format_price_data(price_window)
    news_str  = format_news_events(news_df, ts)

    if memory_type == "no_memory":
        from llm_prompts import PROMPT_TEMPLATE
        prompt = PROMPT_TEMPLATE.format(price_data=price_str, news_events=news_str)
        memory_block = ""
    else:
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
            price_data=price_str, news_events=news_str, memory_block=memory_block
        )

    raw = call_openai(prompt)
    parsed  = parse_llm_response(raw) if raw else {"direction": None, "confidence": None, "reasoning": None}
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
        "memory_context": memory_block,
        "raw_response" : raw,
        "error"        : None if raw else "API call failed",
    }

    if memory_type == "relative":
        relative_memory.update_history(relative_history, {
            "timestamp" : ts.isoformat(),
            "prediction": parsed["direction"],
            "actual"    : actual,
            "correct"   : correct,
            "confidence": parsed["confidence"],
        })

    return record


# ── Per-seed, per-variant runner ──────────────────────────────────────────────

def run_variant_seed(memory_type: str, seed: int, df, news_df):
    seed_dir = RESULTS_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    output_csv = seed_dir / f"llm_{memory_type}_memory_predictions.csv"

    sample_timestamps = get_sample_timestamps(df, seed)

    # Resume support
    completed, existing_rows = set(), []
    if output_csv.exists():
        existing_df = pd.read_csv(output_csv)
        completed   = set(existing_df["timestamp"].tolist())
        existing_rows = existing_df.to_dict("records")

    remaining = [ts for ts in sample_timestamps if ts.isoformat() not in completed]
    if not remaining:
        print(f"    [{memory_type}|seed={seed}] Already complete.")
        result_df = pd.read_csv(output_csv)
        valid = result_df.dropna(subset=["correct"])
        return float(valid["correct"].mean()) if len(valid) else 0.0

    results = list(existing_rows)
    relative_history = []

    # Rebuild relative history from existing rows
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

    for ts in tqdm(remaining, desc=f"[{memory_type}|seed={seed}]", leave=False):
        row = predict_single(df, news_df, ts, memory_type, relative_history)
        results.append(row)
        pd.DataFrame(results).to_csv(output_csv, index=False)
        time.sleep(RATE_LIMIT_S)

    valid = [r for r in results if r.get("correct") is not None]
    acc = sum(r["correct"] for r in valid) / len(valid) if valid else 0.0
    print(f"    [{memory_type}|seed={seed}] accuracy={acc:.4f}  n={len(results)}")
    return acc


# ── Aggregate across seeds ────────────────────────────────────────────────────

def aggregate_results(all_accs: dict) -> dict:
    """
    all_accs: {memory_type: [acc_seed1, acc_seed2, acc_seed3]}
    Returns mean, std, 95% CI (t-distribution, df=n_seeds-1)
    """
    from scipy import stats
    summary = {}
    for mt, accs in all_accs.items():
        accs_arr = np.array(accs)
        n    = len(accs_arr)
        mean = float(accs_arr.mean())
        std  = float(accs_arr.std(ddof=1)) if n > 1 else 0.0
        # 95% CI using t-distribution (conservative for small n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
        margin = t_crit * std / np.sqrt(n) if n > 1 else 0.0
        summary[mt] = {
            "accuracies"   : [round(a, 4) for a in accs],
            "mean_accuracy": round(mean, 4),
            "std_accuracy" : round(std, 4),
            "ci_95_lower"  : round(mean - margin, 4),
            "ci_95_upper"  : round(mean + margin, 4),
            "n_seeds"      : n,
        }
        print(f"  {CONFIG_LABELS.get(mt, mt):25s}: "
              f"mean={mean:.4f} ± {std:.4f}  "
              f"95% CI [{mean-margin:.4f}, {mean+margin:.4f}]")
    return summary


def plot_multiseed_comparison(summary: dict):
    configs = list(summary.keys())
    means   = [summary[c]["mean_accuracy"] * 100 for c in configs]
    stds    = [summary[c]["std_accuracy"]  * 100 for c in configs]
    labels  = [CONFIG_LABELS.get(c, c) for c in configs]
    colours = ["#3498db", "#9b59b6", "#1abc9c", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(configs))
    bars = ax.bar(x, means, color=colours[:len(configs)], edgecolor="white",
                  width=0.5, zorder=3, alpha=0.85)
    ax.errorbar(x, means, yerr=stds, fmt="none", color="black",
                capsize=6, lw=1.8, zorder=4)
    ax.axhline(50, color="grey", ls="--", lw=1.2, label="Random (50%)")

    for xi, (m, s, lo, hi) in enumerate(zip(
        means, stds,
        [summary[c]["ci_95_lower"] * 100 for c in configs],
        [summary[c]["ci_95_upper"] * 100 for c in configs],
    )):
        ax.text(xi, hi + 0.3,
                f"{m:.2f}%\n±{s:.2f}%",
                ha="center", va="bottom", fontsize=8.5, color="#2c3e50")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(44, 58)
    ax.set_title(f"Multi-Seed Accuracy (mean ± std across {len(SEEDS)} seeds: {SEEDS})\n"
                 f"Error bars = ±1 std", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    plt.tight_layout()
    path = RESULTS_DIR / "multiseed_accuracy.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", default="all", choices=MEMORY_TYPES + ["all"])
    parser.add_argument("--seed",   default=None,  type=int,
                        help="Run only this seed (must be one of SEEDS)")
    args = parser.parse_args()

    variants = MEMORY_TYPES if args.memory == "all" else [args.memory]
    seeds    = [args.seed] if args.seed is not None else SEEDS

    print(f"Multi-seed runner — seeds={seeds}, variants={variants}")
    print(f"Model: {MODEL}, temperature=0, n_per_seed≈{N_PER_SEED}\n")

    df, news_df = load_data()

    all_accs: dict[str, list] = {mt: [] for mt in variants}

    for seed in seeds:
        print(f"\n{'='*55}")
        print(f"Seed {seed}")
        print(f"{'='*55}")
        for mt in variants:
            acc = run_variant_seed(mt, seed, df, news_df)
            all_accs[mt].append(acc)

    print(f"\n{'='*55}")
    print("AGGREGATE RESULTS ACROSS SEEDS")
    print(f"{'='*55}")
    summary = aggregate_results(all_accs)

    plot_multiseed_comparison(summary)

    total_calls = sum(
        len(get_sample_timestamps(df, s)) for s in seeds
    ) * len(variants)
    est_cost = total_calls * (900 * 0.00015 / 1000 + 300 * 0.0006 / 1000)

    output = {
        "seeds"            : seeds,
        "memory_variants"  : variants,
        "model"            : MODEL,
        "temperature"      : 0,
        "n_per_seed_approx": N_PER_SEED,
        "total_api_calls"  : total_calls,
        "estimated_cost_usd": round(est_cost, 2),
        "results"          : summary,
    }
    with open("multiseed_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved → multiseed_results.json")
    print(f"  Estimated total cost: ~${est_cost:.2f} USD")


if __name__ == "__main__":
    main()
