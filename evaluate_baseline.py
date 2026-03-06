"""
evaluate_baseline.py
--------------------
Task 6: Record Baseline Performance

Loads the trained LSTM from trained_lstm_model.pt and scaler from scaler.pkl,
runs predictions on the test set (2023-01-01 → 2024-12-31), computes all
required metrics, updates baseline_results.json, and saves 4 plots to
results/baseline_plots/.

Run: python evaluate_baseline.py
"""

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless rendering — no display required
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ── Import model class and pipeline helpers from Task 4/5 script ──────────────
from baseline_lstm import (
    DEVICE,
    HORIZON,
    LOOKBACK,
    LSTMModel,
    create_sequences,
    make_target,
    prepare_features,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR        = Path("data")
OHLCV_PATH      = DATA_DIR / "bitcoin_ohlcv_hourly.csv"
REGIMES_PATH    = DATA_DIR / "bitcoin_regimes.csv"
MODEL_PATH      = Path("trained_lstm_model.pt")
SCALER_PATH     = Path("scaler.pkl")
RESULTS_PATH    = Path("baseline_results.json")
PLOT_DIR        = Path("results/baseline_plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Chronological split boundaries (must match baseline_lstm.py)
TRAIN_END = "2022-01-01"
VAL_END   = "2023-01-01"


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load data and generate predictions for the full dataset
#     (test-set metrics are computed strictly on the test split;
#      the full-dataset predictions are used only for the regime chart)
# ─────────────────────────────────────────────────────────────────────────────

def load_and_predict():
    print("Loading OHLCV data …")
    df_raw = pd.read_csv(OHLCV_PATH, parse_dates=["timestamp"], index_col="timestamp")
    df_raw.sort_index(inplace=True)

    print("Engineering features …")
    df_feat = prepare_features(df_raw)
    target   = make_target(df_raw, df_feat.index)

    valid_mask = target.notna()
    df_feat = df_feat.loc[valid_mask]
    target  = target.loc[valid_mask]

    print("Loading scaler and model …")
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    # Fit was done on training data only; here we just transform
    X_all_sc = scaler.transform(df_feat.values)
    y_all    = target.values
    ts_all   = df_feat.index   # timestamps aligned with features

    # Build sequences over the FULL dataset for the regime visualisation
    X_seq, y_seq = create_sequences(X_all_sc, y_all)
    # Timestamps corresponding to the last step of each window (the prediction point)
    ts_seq = ts_all[LOOKBACK - 1:]

    n_features = X_seq.shape[2]
    model = LSTMModel(n_features).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()

    print("Running inference over full dataset …")
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X_seq.astype("float32")).to(DEVICE)),
        batch_size=512, shuffle=False,
    )
    all_probs = []
    with torch.no_grad():
        for (Xb,) in loader:
            probs = torch.sigmoid(model(Xb)).cpu().numpy()
            all_probs.extend(probs)

    probs_arr = np.array(all_probs)
    preds_arr = (probs_arr > 0.5).astype(int)

    # Build a DataFrame aligned by timestamp
    df_pred = pd.DataFrame(
        {"actual": y_seq, "pred": preds_arr, "prob": probs_arr},
        index=ts_seq,
    )

    # Attach 1-hour forward return (for trading simulation) — no lookahead
    # because return[t] = (close[t+1] - close[t]) / close[t] is known at t+1
    close = df_raw["close"]
    df_pred["ret_1h"] = close.pct_change().shift(-1).loc[df_pred.index]

    # Test period: 2023-01-01 to 2024-12-31 (inclusive), per spec
    test_mask = (df_pred.index >= VAL_END) & (df_pred.index < "2025-01-01")
    df_test   = df_pred.loc[test_mask].copy()

    return df_pred, df_test, df_raw, close


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Classification metrics  (test set only)
# ─────────────────────────────────────────────────────────────────────────────

def classification_metrics(df_test: pd.DataFrame) -> dict:
    y_true = df_test["actual"].values.astype(int)
    y_pred = df_test["pred"].values.astype(int)

    acc  = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec  = float(recall_score(y_true, y_pred, zero_division=0))
    f1   = float(f1_score(y_true, y_pred, zero_division=0))
    cm   = confusion_matrix(y_true, y_pred).tolist()

    print(f"\n── Classification metrics (test 2023-2024) ──────────────────")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1       : {f1:.4f}")
    print(f"  CM       : {cm}")
    print(classification_report(y_true, y_pred, target_names=["DOWN", "UP"]))

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1, "cm": cm}


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Trading simulation  (test set only)
#     Strategy : long when pred=UP, cash when pred=DOWN
#     Benchmark: buy-and-hold (always long)
# ─────────────────────────────────────────────────────────────────────────────

def trading_simulation(df_test: pd.DataFrame) -> dict:
    df = df_test.dropna(subset=["ret_1h"]).copy()

    # Hourly returns
    strat_ret = df["ret_1h"] * df["pred"]        # invested only when pred=UP
    bnh_ret   = df["ret_1h"]                      # always invested

    # Cumulative equity curves (start at 1.0)
    strat_eq = (1 + strat_ret).cumprod()
    bnh_eq   = (1 + bnh_ret).cumprod()

    def total_return(eq): return float(eq.iloc[-1] - 1)

    def sharpe(ret):
        """Annualised Sharpe ratio from hourly returns (8760 hours/year)."""
        mu  = ret.mean()
        sig = ret.std()
        return float(mu / sig * np.sqrt(8760)) if sig > 1e-9 else 0.0

    def max_drawdown(eq):
        roll_max = eq.cummax()
        dd = (eq - roll_max) / roll_max
        return float(dd.min())

    def win_rate(ret, pred):
        """Fraction of UP-predicted periods where BTC actually rose."""
        invested = pred == 1
        return float((ret[invested] > 0).mean()) if invested.sum() > 0 else 0.0

    sim = {
        "total_return"       : round(total_return(strat_eq), 4),
        "buy_hold_return"    : round(total_return(bnh_eq), 4),
        "sharpe_ratio"       : round(sharpe(strat_ret), 4),
        "buy_hold_sharpe"    : round(sharpe(bnh_ret), 4),
        "max_drawdown"       : round(max_drawdown(strat_eq), 4),
        "buy_hold_drawdown"  : round(max_drawdown(bnh_eq), 4),
        "win_rate"           : round(win_rate(df["ret_1h"], df["pred"]), 4),
        "pct_time_invested"  : round(float(df["pred"].mean()), 4),
    }

    print(f"\n── Trading simulation (test 2023-2024) ──────────────────────")
    for k, v in sim.items():
        print(f"  {k:<24}: {v}")

    return sim, strat_eq, bnh_eq


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Temporal performance (test set)
# ─────────────────────────────────────────────────────────────────────────────

def temporal_performance(df_test: pd.DataFrame, df_all: pd.DataFrame) -> dict:
    """
    Returns dicts for by-month, by-regime, and by-volatility accuracy.
    Regime accuracy is computed across the FULL dataset so all 8 regimes appear.
    """

    # ── 4a. By calendar month ─────────────────────────────────────────────────
    df_test = df_test.copy()
    df_test["month"] = df_test.index.to_series().dt.to_period("M").astype(str)
    monthly = (
        df_test.groupby("month")
        .apply(lambda g: accuracy_score(g["actual"].astype(int), g["pred"].astype(int)))
        .rename("accuracy")
        .reset_index()
    )
    monthly_dict = dict(zip(monthly["month"], monthly["accuracy"].round(4)))

    print(f"\n── Monthly accuracy (test period) ───────────────────────────")
    for m, a in monthly_dict.items():
        print(f"  {m}: {a:.4f}")

    # ── 4b. By regime (full dataset — for diagnostic visualisation) ────────────
    regimes_df = pd.read_csv(REGIMES_PATH, parse_dates=["start_date", "end_date"])

    def assign_regime(ts, regimes_df):
        for _, row in regimes_df.iterrows():
            if row["start_date"] <= ts.normalize() <= row["end_date"]:
                return row["regime_name"]
        return "Unknown"

    df_all = df_all.copy()
    df_all["regime"] = df_all.index.to_series().apply(
        lambda ts: assign_regime(pd.Timestamp(ts).tz_localize(None) if ts.tzinfo else pd.Timestamp(ts), regimes_df)
    )
    regime_acc = (
        df_all.groupby("regime")
        .apply(lambda g: accuracy_score(g["actual"].astype(int), g["pred"].astype(int)))
        .rename("accuracy")
        .reset_index()
    )
    # Preserve chronological order of regimes
    regime_order = regimes_df["regime_name"].tolist()
    regime_acc["order"] = regime_acc["regime"].map(
        {r: i for i, r in enumerate(regime_order)}
    )
    regime_acc = regime_acc.sort_values("order").drop(columns="order")
    regime_dict = dict(zip(regime_acc["regime"], regime_acc["accuracy"].round(4)))

    print(f"\n── Accuracy by regime (full dataset) ────────────────────────")
    for r, a in regime_dict.items():
        print(f"  {r}: {a:.4f}")

    # ── 4c. By volatility (test set — rolling 168h std of log-returns) ─────────
    df_test["log_ret"] = np.log1p(df_test["ret_1h"].fillna(0))
    df_test["vol"]     = df_test["log_ret"].rolling(168, min_periods=24).std()
    terciles = df_test["vol"].quantile([1/3, 2/3])
    def vol_label(v):
        if pd.isna(v): return None
        if v <= terciles.iloc[0]: return "Low"
        if v <= terciles.iloc[1]: return "Medium"
        return "High"
    df_test["vol_regime"] = df_test["vol"].map(vol_label)
    vol_acc = (
        df_test.dropna(subset=["vol_regime"])
        .groupby("vol_regime")
        .apply(lambda g: accuracy_score(g["actual"].astype(int), g["pred"].astype(int)))
        .rename("accuracy")
        .reindex(["Low", "Medium", "High"])
    )
    vol_dict = vol_acc.dropna().round(4).to_dict()

    print(f"\n── Accuracy by volatility regime (test) ─────────────────────")
    for v, a in vol_dict.items():
        print(f"  {v} vol: {a:.4f}")

    return {
        "by_month"      : monthly_dict,
        "by_regime"     : regime_dict,
        "by_volatility" : vol_dict,
    }, regime_acc, df_test


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Visualisations
# ─────────────────────────────────────────────────────────────────────────────

STYLE = {
    "up_col"      : "#2ecc71",   # green
    "down_col"    : "#e74c3c",   # red
    "strat_col"   : "#3498db",   # blue
    "bnh_col"     : "#e67e22",   # orange
    "grid_alpha"  : 0.25,
    "fig_dpi"     : 120,
}


def plot_predictions_vs_actual(df_test: pd.DataFrame, close: pd.Series):
    """
    Plot 1: BTC price with UP/DOWN prediction shading on the test period.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})

    # Top: price
    close_test = close.loc[df_test.index]
    ax1.plot(close_test.index, close_test.values, color="#2c3e50", lw=0.8, label="BTC Close")

    # Shade correct vs incorrect predictions
    for ts, row in df_test.iterrows():
        colour = STYLE["up_col"] if row["pred"] == 1 else STYLE["down_col"]
        alpha  = 0.12
        ax1.axvline(ts, color=colour, alpha=alpha, lw=0.4)

    ax1.set_ylabel("Price (USD)")
    ax1.set_title("LSTM Baseline — Predictions vs Actual (2023-2024 Test Set)", fontsize=13)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.grid(axis="y", alpha=STYLE["grid_alpha"])

    # Bottom: prediction signal  (1=UP, 0=DOWN)
    ax2.fill_between(df_test.index, df_test["pred"], step="post",
                     color=STYLE["strat_col"], alpha=0.6, label="Prediction (1=UP)")
    ax2.set_ylabel("Signal")
    ax2.set_ylim(-0.1, 1.3)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["DOWN", "UP"])
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax2.grid(axis="x", alpha=STYLE["grid_alpha"])
    ax2.legend(fontsize=9)

    plt.tight_layout()
    path = PLOT_DIR / "1_predictions_vs_actual.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_confusion_matrix(df_test: pd.DataFrame):
    """
    Plot 2: Confusion matrix heatmap.
    """
    y_true = df_test["actual"].values.astype(int)
    y_pred = df_test["pred"].values.astype(int)
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm / cm.sum() * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_pct,
        annot=np.array([[f"{v:.1f}%\n({cm[i,j]:,})" for j, v in enumerate(row)]
                         for i, row in enumerate(cm_pct)]),
        fmt="", cmap="Blues", linewidths=0.5,
        xticklabels=["Pred DOWN", "Pred UP"],
        yticklabels=["Actual DOWN", "Actual UP"],
        ax=ax, cbar_kws={"label": "% of all samples"},
    )
    acc = accuracy_score(y_true, y_pred)
    ax.set_title(f"Confusion Matrix — LSTM Baseline\nTest Accuracy: {acc:.2%}", fontsize=12)
    plt.tight_layout()
    path = PLOT_DIR / "2_confusion_matrix.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_equity_curve(strat_eq: pd.Series, bnh_eq: pd.Series):
    """
    Plot 3: Cumulative equity — strategy vs buy-and-hold.
    """
    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(strat_eq.index, strat_eq.values * 100 - 100,
            color=STYLE["strat_col"], lw=1.5, label="LSTM Strategy (long when UP)")
    ax.plot(bnh_eq.index, bnh_eq.values * 100 - 100,
            color=STYLE["bnh_col"], lw=1.5, ls="--", label="Buy & Hold")
    ax.axhline(0, color="black", lw=0.6, ls=":")

    ax.set_ylabel("Cumulative Return (%)")
    ax.set_title("Equity Curve — LSTM Strategy vs Buy & Hold (2023-2024 Test Set)", fontsize=12)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.0f}%"))
    ax.grid(alpha=STYLE["grid_alpha"])
    ax.legend(fontsize=10)

    # Annotate final returns
    final_strat = float(strat_eq.iloc[-1] * 100 - 100)
    final_bnh   = float(bnh_eq.iloc[-1]   * 100 - 100)
    ax.annotate(f"{final_strat:+.1f}%", xy=(strat_eq.index[-1], final_strat),
                xytext=(-60, 6), textcoords="offset points",
                color=STYLE["strat_col"], fontsize=9,
                arrowprops=dict(arrowstyle="-", color=STYLE["strat_col"], lw=0.8))
    ax.annotate(f"{final_bnh:+.1f}%", xy=(bnh_eq.index[-1], final_bnh),
                xytext=(-60, -14), textcoords="offset points",
                color=STYLE["bnh_col"], fontsize=9,
                arrowprops=dict(arrowstyle="-", color=STYLE["bnh_col"], lw=0.8))

    plt.tight_layout()
    path = PLOT_DIR / "3_equity_curve.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_accuracy_by_regime(regime_acc: pd.DataFrame):
    """
    Plot 4: Accuracy per market regime (full dataset — training+val+test).
    Test regime (ETF Anticipation) is highlighted.
    """
    labels = regime_acc["regime"].tolist()
    accs   = regime_acc["accuracy"].values

    # Wrap long labels
    def wrap(s, n=18):
        words = s.split()
        lines, line = [], []
        for w in words:
            if sum(len(x) for x in line) + len(line) + len(w) > n:
                lines.append(" ".join(line)); line = [w]
            else:
                line.append(w)
        lines.append(" ".join(line))
        return "\n".join(lines)

    short_labels = [wrap(l) for l in labels]

    # Colour: highlight test regime (last one in the sorted list)
    colours = [STYLE["strat_col"]] * len(labels)
    test_regime = "ETF Anticipation and Approval"
    for i, l in enumerate(labels):
        if l == test_regime:
            colours[i] = STYLE["up_col"]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(labels)), accs * 100, color=colours, edgecolor="white",
                  width=0.65, zorder=3)
    ax.axhline(50, color="grey", lw=1.2, ls="--", label="Random baseline (50%)")

    # Annotate each bar
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.4,
                f"{acc:.1%}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(short_labels, fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, max(accs) * 100 + 8)
    ax.set_title("LSTM Accuracy by Market Regime\n"
                 "(full dataset; green = test regime)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=STYLE["grid_alpha"], zorder=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    plt.tight_layout()
    path = PLOT_DIR / "4_accuracy_by_regime.png"
    fig.savefig(path, dpi=STYLE["fig_dpi"])
    plt.close(fig)
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Save / update baseline_results.json
# ─────────────────────────────────────────────────────────────────────────────

def save_results(clf: dict, sim: dict, temporal: dict):
    # Load existing metadata written by baseline_lstm.py
    existing = {}
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as f:
            existing = json.load(f)

    results = {
        **existing,
        "metrics": {
            "accuracy" : round(clf["accuracy"],  4),
            "precision": round(clf["precision"], 4),
            "recall"   : round(clf["recall"],    4),
            "f1_score" : round(clf["f1_score"],  4),
        },
        "confusion_matrix": clf["cm"],
        "trading_simulation": {
            "total_return"      : sim["total_return"],
            "buy_hold_return"   : sim["buy_hold_return"],
            "sharpe_ratio"      : sim["sharpe_ratio"],
            "buy_hold_sharpe"   : sim["buy_hold_sharpe"],
            "max_drawdown"      : sim["max_drawdown"],
            "buy_hold_drawdown" : sim["buy_hold_drawdown"],
            "win_rate"          : sim["win_rate"],
            "pct_time_invested" : sim["pct_time_invested"],
        },
        "temporal_performance": {
            "by_month"     : temporal["by_month"],
            "by_regime"    : temporal["by_regime"],
            "by_volatility": temporal["by_volatility"],
        },
        "notes": (
            existing.get("notes", "") +
            " evaluate_baseline.py ran full Task-6 analysis."
        ),
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {RESULTS_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("LSTM Baseline — Task 6: Record Performance")
    print("=" * 60)

    # Step 1: load data + model, generate predictions
    df_all, df_test, df_raw, close = load_and_predict()

    # Step 2: classification metrics (test only)
    clf = classification_metrics(df_test)

    # Step 3: trading simulation (test only)
    sim, strat_eq, bnh_eq = trading_simulation(df_test)

    # Step 4: temporal breakdown
    temporal, regime_acc, df_test_vol = temporal_performance(df_test, df_all)

    # Step 5: generate plots
    print("\nGenerating plots …")
    plot_predictions_vs_actual(df_test, close)
    plot_confusion_matrix(df_test)
    plot_equity_curve(strat_eq, bnh_eq)
    plot_accuracy_by_regime(regime_acc)

    # Step 6: save updated JSON
    save_results(clf, sim, temporal)

    print("\n" + "=" * 60)
    print("Task 6 complete. Deliverables:")
    print(f"  evaluate_baseline.py")
    print(f"  {RESULTS_PATH}")
    for p in sorted(PLOT_DIR.iterdir()):
        print(f"  {p}")
    print("=" * 60)


if __name__ == "__main__":
    main()
