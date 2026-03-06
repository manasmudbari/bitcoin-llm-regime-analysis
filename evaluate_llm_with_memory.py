"""
evaluate_llm_with_memory.py
---------------------------
Week 4: Evaluate and compare all 5 LLM configurations:
  - No memory (Week 3 baseline)
  - Regime memory
  - News memory
  - Similarity memory
  - Relative memory

Produces llm_memory_results.json and 5 publication-ready plots.

Run:
    python evaluate_llm_with_memory.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = Path("data")
RESULTS_DIR = Path("results")
PLOT_DIR    = RESULTS_DIR / "llm_memory_plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

REGIMES_PATH   = DATA_DIR / "bitcoin_regimes.csv"
BASELINE_JSON  = Path("baseline_results.json")
NO_MEM_JSON    = Path("llm_no_memory_results.json")
OUTPUT_JSON    = Path("llm_memory_results.json")

MEMORY_TYPES  = ["regime", "news", "similarity", "relative"]
CONFIG_LABELS = {
    "no_memory" : "LLM (No Memory)",
    "regime"    : "LLM + Regime",
    "news"      : "LLM + News",
    "similarity": "LLM + Similarity",
    "relative"  : "LLM + Relative",
}

COLOURS = {
    "lstm"      : "#e67e22",
    "no_memory" : "#95a5a6",
    "regime"    : "#3498db",
    "news"      : "#9b59b6",
    "similarity": "#1abc9c",
    "relative"  : "#e74c3c",
}

STYLE = {"grid_alpha": 0.25, "fig_dpi": 130}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_predictions(memory_type: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / f"llm_{memory_type}_memory_predictions.csv"
    if not path.exists():
        print(f"  WARNING: {path} not found — skipping {memory_type}")
        return None
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.dropna(subset=["prediction", "actual"]).copy()
    df["pred_bin"]   = (df["prediction"] == "UP").astype(int)
    df["actual_bin"] = (df["actual"]     == "UP").astype(int)
    return df


def load_no_memory_predictions() -> pd.DataFrame | None:
    path = RESULTS_DIR / "llm_no_memory_predictions.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.dropna(subset=["prediction", "actual"]).copy()
    df["pred_bin"]   = (df["prediction"] == "UP").astype(int)
    df["actual_bin"] = (df["actual"]     == "UP").astype(int)
    return df


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(df: pd.DataFrame) -> dict:
    y_true = df["actual_bin"].values
    y_pred = df["pred_bin"].values
    return {
        "accuracy" : round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall"   : round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score" : round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "avg_confidence": round(float(df["confidence"].dropna().mean()), 1)
                          if "confidence" in df.columns else None,
        "n"        : int(len(df)),
    }


def by_regime(df: pd.DataFrame) -> dict:
    regimes_df = pd.read_csv(REGIMES_PATH, parse_dates=["start_date", "end_date"])

    def assign(ts):
        ts = ts.tz_localize(None) if ts.tzinfo else ts
        for _, row in regimes_df.iterrows():
            if row["start_date"] <= ts <= row["end_date"]:
                return row["regime_name"]
        return "Unknown"

    df = df.copy()
    df["regime"] = df["timestamp"].apply(assign)
    result = {}
    for regime, grp in df.groupby("regime"):
        result[regime] = {
            "accuracy": round(float(accuracy_score(grp["actual_bin"], grp["pred_bin"])), 4),
            "count"   : int(len(grp)),
        }
    return result


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_accuracy_comparison(metrics_all: dict, baseline_acc: float):
    """Plot 1: Accuracy bar chart — LSTM + all 5 LLM variants."""
    configs = ["lstm"] + list(metrics_all.keys())
    accs    = [baseline_acc * 100] + [metrics_all[c]["accuracy"] * 100 for c in metrics_all]
    labels  = ["LSTM Baseline"] + [CONFIG_LABELS.get(c, c) for c in metrics_all]
    colours = [COLOURS.get(c, "#aaa") for c in configs]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(labels, accs, color=colours, edgecolor="white", width=0.55, zorder=3)
    ax.axhline(50, color="grey", ls="--", lw=1.2, label="Random (50%)")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f"{acc:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(44, max(accs) + 4)
    ax.set_title("Accuracy Comparison: LSTM vs LLM Memory Variants (2023-2024 Test Set)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=STYLE["grid_alpha"], zorder=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    path = PLOT_DIR / "1_accuracy_comparison.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_metrics_radar(metrics_all: dict):
    """Plot 2: Radar chart of accuracy/precision/recall/F1 for all LLM variants."""
    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    configs     = list(metrics_all.keys())
    N           = len(metric_keys)
    angles      = [n / N * 2 * np.pi for n in range(N)] + [0]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    for cfg in configs:
        values = [metrics_all[cfg][k] for k in metric_keys] + [metrics_all[cfg][metric_keys[0]]]
        ax.plot(angles, values, "o-", lw=1.5, label=CONFIG_LABELS.get(cfg, cfg),
                color=COLOURS.get(cfg, "#aaa"))
        ax.fill(angles, values, alpha=0.07, color=COLOURS.get(cfg, "#aaa"))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1"], fontsize=10)
    ax.set_ylim(0.3, 0.75)
    ax.set_title("LLM Memory Variants — Metric Radar", fontsize=12, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    plt.tight_layout()
    path = PLOT_DIR / "2_metrics_radar.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_regime_heatmap(regime_all: dict):
    """Plot 3: Heatmap of accuracy per regime per memory variant."""
    regimes_df = pd.read_csv(REGIMES_PATH)
    regime_order = regimes_df["regime_name"].tolist()

    configs = list(regime_all.keys())
    data = []
    for regime in regime_order:
        row = []
        for cfg in configs:
            acc = regime_all[cfg].get(regime, {}).get("accuracy", np.nan)
            row.append(acc)
        data.append(row)

    df_heat = pd.DataFrame(data, index=regime_order,
                           columns=[CONFIG_LABELS.get(c, c) for c in configs])

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        df_heat, annot=True, fmt=".2f", cmap="RdYlGn",
        vmin=0.4, vmax=0.7, linewidths=0.5,
        ax=ax, cbar_kws={"label": "Accuracy"},
    )
    ax.set_title("Accuracy by Market Regime — All Memory Variants", fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=20, ha="right", fontsize=9)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    path = PLOT_DIR / "3_regime_heatmap.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_rolling_accuracy(dfs_all: dict):
    """Plot 4: 30-day rolling accuracy over time for all variants."""
    fig, ax = plt.subplots(figsize=(14, 5))

    for cfg, df in dfs_all.items():
        if df is None:
            continue
        df = df.sort_values("timestamp").copy()
        df["correct_int"] = df["correct"].astype(float)
        df = df.set_index("timestamp")
        rolling = df["correct_int"].rolling("30D").mean() * 100
        ax.plot(rolling.index, rolling.values, lw=1.5,
                label=CONFIG_LABELS.get(cfg, cfg), color=COLOURS.get(cfg, "#aaa"))

    ax.axhline(50, color="grey", ls="--", lw=1, label="Random (50%)")
    ax.set_ylabel("30-day Rolling Accuracy (%)")
    ax.set_title("Rolling Accuracy Over Time — LLM Memory Variants", fontsize=12)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax.grid(alpha=STYLE["grid_alpha"])
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    path = PLOT_DIR / "4_rolling_accuracy.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_improvement_over_no_memory(metrics_all: dict):
    """Plot 5: Accuracy delta of each memory type vs no-memory baseline."""
    if "no_memory" not in metrics_all:
        return
    base_acc = metrics_all["no_memory"]["accuracy"]
    memory_configs = [c for c in metrics_all if c != "no_memory"]
    deltas  = [(metrics_all[c]["accuracy"] - base_acc) * 100 for c in memory_configs]
    labels  = [CONFIG_LABELS.get(c, c) for c in memory_configs]
    colours = [COLOURS.get(c) if d >= 0 else "#e74c3c" for c, d in zip(memory_configs, deltas)]

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.barh(labels, deltas, color=colours, edgecolor="white", height=0.5, zorder=3)
    ax.axvline(0, color="black", lw=0.8)
    for bar, d in zip(bars, deltas):
        ax.text(d + (0.05 if d >= 0 else -0.05),
                bar.get_y() + bar.get_height() / 2,
                f"{d:+.2f}%", va="center",
                ha="left" if d >= 0 else "right", fontsize=10, fontweight="bold")
    ax.set_xlabel("Accuracy Δ vs LLM No Memory (%)")
    ax.set_title("Memory Type Improvement over No-Memory Baseline", fontsize=12)
    ax.grid(axis="x", alpha=STYLE["grid_alpha"], zorder=0)
    plt.tight_layout()
    path = PLOT_DIR / "5_improvement_over_no_memory.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Save results ──────────────────────────────────────────────────────────────

def save_results(metrics_all: dict, regime_all: dict, baseline: dict):
    baseline_acc = baseline.get("metrics", {}).get("accuracy")
    no_mem_acc   = metrics_all.get("no_memory", {}).get("accuracy")

    results = {
        "experiment"    : "LLM with Memory — Week 4",
        "model"         : "gpt-4o-mini",
        "test_period"   : "2023-01-01 to 2024-12-31",
        "memory_types"  : list(metrics_all.keys()),
        "reproducibility": {
            "temperature"    : 0,
            "model_pinned"   : "gpt-4o-mini",
            "numpy_seed"     : 42,
            "sample_strategy": "1 prediction per day at midnight UTC",
            "memory_contexts": "logged verbatim in each predictions CSV",
        },
        "metrics_by_variant": metrics_all,
        "regime_accuracy"   : regime_all,
        "comparison": {
            "lstm_baseline_accuracy"     : baseline_acc,
            "no_memory_accuracy"         : no_mem_acc,
            "best_memory_type"           : max(
                (c for c in metrics_all if c != "no_memory"),
                key=lambda c: metrics_all[c]["accuracy"],
                default=None,
            ),
            "improvement_vs_no_memory"   : {
                c: round(metrics_all[c]["accuracy"] - no_mem_acc, 4)
                for c in metrics_all if c != "no_memory" and no_mem_acc
            },
            "improvement_vs_lstm"        : {
                c: round(metrics_all[c]["accuracy"] - baseline_acc, 4)
                for c in metrics_all if baseline_acc
            },
        },
        "cost": {
            "model"            : "gpt-4o-mini",
            "variants_run"     : len(metrics_all) - (1 if "no_memory" in metrics_all else 0),
            "total_api_calls"  : sum(metrics_all[c].get("n", 0)
                                     for c in metrics_all if c != "no_memory"),
            "estimated_cost_usd": round(
                sum(metrics_all[c].get("n", 0) for c in metrics_all if c != "no_memory")
                * (900 * 0.00015 / 1000 + 300 * 0.0006 / 1000), 2
            ),
        },
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {OUTPUT_JSON}")
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("LLM with Memory — Evaluate All Variants")
    print("=" * 60)

    baseline = {}
    if BASELINE_JSON.exists():
        with open(BASELINE_JSON) as f:
            baseline = json.load(f)

    # Load all prediction DataFrames
    dfs_all = {"no_memory": load_no_memory_predictions()}
    for mt in MEMORY_TYPES:
        dfs_all[mt] = load_predictions(mt)

    # Compute metrics for each available variant
    metrics_all = {}
    regime_all  = {}
    for cfg, df in dfs_all.items():
        if df is not None and len(df) > 0:
            metrics_all[cfg] = compute_metrics(df)
            regime_all[cfg]  = by_regime(df)
            print(f"  {CONFIG_LABELS.get(cfg, cfg):25s}: accuracy={metrics_all[cfg]['accuracy']:.4f}  n={metrics_all[cfg]['n']}")

    if not metrics_all:
        print("No prediction files found. Run llm_with_memory.py first.")
        return

    print("\nGenerating plots …")
    baseline_acc = baseline.get("metrics", {}).get("accuracy", 0.5)
    plot_accuracy_comparison(metrics_all, baseline_acc)
    plot_metrics_radar({k: v for k, v in metrics_all.items() if k != "no_memory"})
    plot_regime_heatmap(regime_all)
    plot_rolling_accuracy(dfs_all)
    plot_improvement_over_no_memory(metrics_all)

    results = save_results(metrics_all, regime_all, baseline)

    print("\n" + "=" * 60)
    print("Week 4 evaluation complete. Deliverables:")
    print(f"  {OUTPUT_JSON}")
    for p in sorted(PLOT_DIR.iterdir()):
        print(f"  {p}")
    print("=" * 60)

    best = results["comparison"].get("best_memory_type")
    if best:
        delta = results["comparison"]["improvement_vs_no_memory"].get(best, 0)
        print(f"\nBest memory type: {best}  (Δ={delta:+.4f} vs no-memory baseline)")


if __name__ == "__main__":
    main()
