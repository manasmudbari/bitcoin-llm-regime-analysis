"""
evaluate_llm_no_memory.py
-------------------------
Task 9: Evaluate LLM (no memory) predictions and compare to LSTM baseline.

Run after llm_no_memory.py has completed:
    python evaluate_llm_no_memory.py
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
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR        = Path("data")
RESULTS_DIR     = Path("results")
PLOT_DIR        = RESULTS_DIR / "llm_no_memory_plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_CSV  = RESULTS_DIR / "llm_no_memory_predictions.csv"
BASELINE_JSON    = Path("baseline_results.json")
REGIMES_PATH     = DATA_DIR / "bitcoin_regimes.csv"
OUTPUT_JSON      = Path("llm_no_memory_results.json")

STYLE = {
    "lstm_col" : "#e67e22",
    "llm_col"  : "#3498db",
    "correct"  : "#2ecc71",
    "wrong"    : "#e74c3c",
    "grid_alpha": 0.25,
    "fig_dpi"  : 120,
}


# ── Load data ─────────────────────────────────────────────────────────────────

def load_predictions() -> pd.DataFrame:
    df = pd.read_csv(PREDICTIONS_CSV, parse_dates=["timestamp"])
    df = df.dropna(subset=["prediction", "actual"]).copy()
    df["pred_bin"]   = (df["prediction"] == "UP").astype(int)
    df["actual_bin"] = (df["actual"]     == "UP").astype(int)
    print(f"Loaded {len(df)} valid predictions")
    return df


def load_baseline() -> dict:
    with open(BASELINE_JSON) as f:
        return json.load(f)


# ── Metrics ───────────────────────────────────────────────────────────────────

def classification_metrics(df: pd.DataFrame) -> dict:
    y_true = df["actual_bin"].values
    y_pred = df["pred_bin"].values

    acc  = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec  = float(recall_score(y_true, y_pred, zero_division=0))
    f1   = float(f1_score(y_true, y_pred, zero_division=0))
    cm   = confusion_matrix(y_true, y_pred).tolist()
    avg_conf = float(df["confidence"].dropna().mean()) if "confidence" in df.columns else None

    print("\n── LLM (no memory) classification metrics ───────────────────")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1       : {f1:.4f}")
    if avg_conf:
        print(f"  Avg conf : {avg_conf:.1f}%")
    print(classification_report(y_true, y_pred, target_names=["DOWN", "UP"]))

    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1_score": f1, "avg_confidence": avg_conf, "cm": cm}


def confidence_calibration(df: pd.DataFrame) -> dict:
    """Check whether stated confidence correlates with actual accuracy."""
    if "confidence" not in df.columns or df["confidence"].isna().all():
        return {}

    bins = [0, 50, 60, 70, 80, 90, 101]
    labels = ["0-50", "50-60", "60-70", "70-80", "80-90", "90-100"]
    calibration = {}
    for lo, hi, label in zip(bins, bins[1:], labels):
        mask = (df["confidence"] >= lo) & (df["confidence"] < hi)
        subset = df[mask]
        if len(subset) > 0:
            calibration[f"{label}%"] = {
                "count"   : int(len(subset)),
                "accuracy": round(float(subset["correct"].mean()), 4),
            }
    return calibration


def by_regime(df: pd.DataFrame) -> dict:
    regimes_df = pd.read_csv(REGIMES_PATH, parse_dates=["start_date", "end_date"])

    def assign_regime(ts):
        ts_naive = ts.tz_localize(None) if ts.tzinfo else ts
        for _, row in regimes_df.iterrows():
            if row["start_date"] <= ts_naive <= row["end_date"]:
                return row["regime_name"]
        return "Unknown"

    df = df.copy()
    df["regime"] = df["timestamp"].apply(assign_regime)
    result = {}
    for regime, grp in df.groupby("regime"):
        result[regime] = {
            "count"   : int(len(grp)),
            "accuracy": round(float(accuracy_score(grp["actual_bin"], grp["pred_bin"])), 4),
        }
    return result


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_accuracy_comparison(llm_acc: float, baseline_acc: float):
    fig, ax = plt.subplots(figsize=(7, 5))
    models = ["LSTM Baseline", "LLM (No Memory)"]
    accs   = [baseline_acc * 100, llm_acc * 100]
    colours = [STYLE["lstm_col"], STYLE["llm_col"]]
    bars = ax.bar(models, accs, color=colours, width=0.4, edgecolor="white", zorder=3)
    ax.axhline(50, color="grey", ls="--", lw=1.2, label="Random baseline (50%)")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3, f"{acc:.2f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(45, max(accs) + 5)
    ax.set_title("Accuracy Comparison: LSTM Baseline vs LLM (No Memory)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=STYLE["grid_alpha"], zorder=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    plt.tight_layout()
    path = PLOT_DIR / "1_accuracy_comparison.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_confidence_calibration(calibration: dict):
    if not calibration:
        print("  Skipping calibration plot (no confidence data)")
        return
    bins   = list(calibration.keys())
    accs   = [v["accuracy"] * 100 for v in calibration.values()]
    counts = [v["count"] for v in calibration.values()]
    mid_points = [int(b.split("-")[0].replace("%","")) + 5 for b in bins]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    ax1.plot(bins, accs, "o-", color=STYLE["llm_col"], lw=2, label="Actual accuracy")
    ax1.axline((0, 50), slope=0, color="grey", ls="--", lw=1, label="Random (50%)")
    ax2.bar(bins, counts, color=STYLE["llm_col"], alpha=0.25, width=0.6, label="Count")

    ax1.set_xlabel("Confidence bin")
    ax1.set_ylabel("Accuracy (%)")
    ax2.set_ylabel("# Predictions")
    ax1.set_title("LLM Confidence Calibration", fontsize=12)
    ax1.set_ylim(30, 90)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    lines1, labels1 = ax1.get_legend_handles_labels()
    ax1.legend(lines1, labels1, fontsize=9, loc="upper left")
    plt.tight_layout()
    path = PLOT_DIR / "2_confidence_calibration.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_predictions_timeline(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(14, 4))
    colours = df["correct"].map({True: STYLE["correct"], False: STYLE["wrong"], None: "grey"})
    ax.scatter(df["timestamp"], df["pred_bin"], c=colours, s=8, alpha=0.7, zorder=3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["DOWN", "UP"])
    ax.set_ylabel("LLM Prediction")
    ax.set_title("LLM (No Memory) Predictions Timeline — Green=Correct, Red=Wrong", fontsize=12)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax.grid(axis="x", alpha=STYLE["grid_alpha"])
    plt.tight_layout()
    path = PLOT_DIR / "3_predictions_timeline.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_regime_performance(llm_regime: dict, baseline_regime: dict):
    # Align regimes present in both
    regimes = [r for r in llm_regime if r in baseline_regime]
    llm_accs  = [llm_regime[r]["accuracy"] * 100 for r in regimes]
    base_accs = [baseline_regime.get(r, 0) * 100 for r in regimes]

    x = np.arange(len(regimes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - width/2, base_accs, width, color=STYLE["lstm_col"],
           label="LSTM Baseline", edgecolor="white", zorder=3)
    ax.bar(x + width/2, llm_accs,  width, color=STYLE["llm_col"],
           label="LLM (No Memory)", edgecolor="white", zorder=3)
    ax.axhline(50, color="grey", ls="--", lw=1, label="Random (50%)")

    def wrap(s, n=16):
        words = s.split()
        lines, line = [], []
        for w in words:
            if sum(len(x) for x in line) + len(line) + len(w) > n:
                lines.append(" ".join(line)); line = [w]
            else:
                line.append(w)
        lines.append(" ".join(line))
        return "\n".join(lines)

    ax.set_xticks(x)
    ax.set_xticklabels([wrap(r) for r in regimes], fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy by Regime: LSTM vs LLM (No Memory)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=STYLE["grid_alpha"], zorder=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    plt.tight_layout()
    path = PLOT_DIR / "4_regime_performance.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Save results ──────────────────────────────────────────────────────────────

def save_results(clf: dict, calibration: dict, regime: dict,
                 baseline: dict, df: pd.DataFrame):
    baseline_acc = baseline.get("metrics", {}).get("accuracy", None)
    results = {
        "model"           : "GPT-4o-mini (No Memory)",
        "test_period"     : "2023-01-01 to 2024-12-31",
        "num_predictions" : int(len(df)),
        "metrics": {
            "accuracy"       : round(clf["accuracy"],  4),
            "precision"      : round(clf["precision"], 4),
            "recall"         : round(clf["recall"],    4),
            "f1_score"       : round(clf["f1_score"],  4),
            "avg_confidence" : round(clf["avg_confidence"], 1) if clf["avg_confidence"] else None,
        },
        "confusion_matrix": clf["cm"],
        "calibration"     : calibration,
        "by_regime"       : regime,
        "comparison_to_baseline": {
            "baseline_accuracy": baseline_acc,
            "llm_accuracy"     : round(clf["accuracy"], 4),
            "improvement"      : round(clf["accuracy"] - baseline_acc, 4) if baseline_acc else None,
            "llm_better"       : clf["accuracy"] > baseline_acc if baseline_acc else None,
        },
        "cost": {
            "total_api_calls" : int(len(df)),
            "model"           : "gpt-4o-mini",
            "estimated_cost_usd": round(len(df) * (800 * 0.00015 / 1000 + 200 * 0.0006 / 1000), 2),
        },
    }
    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {OUTPUT_JSON}")
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("LLM (No Memory) — Task 9: Evaluate Performance")
    print("=" * 60)

    df       = load_predictions()
    baseline = load_baseline()

    clf         = classification_metrics(df)
    calibration = confidence_calibration(df)
    regime      = by_regime(df)

    print("\nGenerating plots …")
    baseline_acc    = baseline.get("metrics", {}).get("accuracy", 0)
    baseline_regime = baseline.get("temporal_performance", {}).get("by_regime", {})

    plot_accuracy_comparison(clf["accuracy"], baseline_acc)
    plot_confidence_calibration(calibration)
    plot_predictions_timeline(df)
    plot_regime_performance(regime, baseline_regime)

    results = save_results(clf, calibration, regime, baseline, df)

    print("\n" + "=" * 60)
    print("Task 9 complete. Deliverables:")
    print(f"  {OUTPUT_JSON}")
    for p in sorted(PLOT_DIR.iterdir()):
        print(f"  {p}")
    print("=" * 60)

    print(f"\nKey result: LLM accuracy = {clf['accuracy']:.2%}  |  "
          f"Baseline = {baseline_acc:.2%}  |  "
          f"Δ = {clf['accuracy'] - baseline_acc:+.2%}")


if __name__ == "__main__":
    main()
