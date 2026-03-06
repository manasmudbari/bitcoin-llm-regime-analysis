"""
lstm_multiseed_runner.py
------------------------
Retrain LSTM baseline with multiple seeds and record accuracy per seed.
Produces mean ± std accuracy for fair statistical comparison with LLM variants.

Seeds: 42, 7, 2025 (same as LLM multi-seed runner)
Each run saves model to: results/seed_{seed}/trained_lstm_model.pt

Run:
    python lstm_multiseed_runner.py
"""

import json
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from baseline_lstm import (
    BATCH_SIZE, DEVICE, EPOCHS, HORIZON, LOOKBACK, LR, PATIENCE,
    LSTMModel, build_lstm_model, create_sequences,
    evaluate_model, make_target, prepare_features, train_model,
)

SEEDS      = [42, 7, 2025]
DATA_PATH  = Path("data/bitcoin_ohlcv_hourly.csv")
RESULTS_DIR = Path("results")
OUTPUT_JSON = Path("lstm_multiseed_results.json")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_seed(seed: int) -> dict:
    print(f"\n{'='*50}")
    print(f"LSTM — Seed {seed}")
    print(f"{'='*50}")

    seed_dir = RESULTS_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    output_path = seed_dir / "lstm_results.json"

    if output_path.exists():
        print(f"  Already complete — loading saved results.")
        with open(output_path) as f:
            return json.load(f)

    set_seed(seed)

    # Load + feature engineering
    df_raw = pd.read_csv(DATA_PATH, parse_dates=["timestamp"], index_col="timestamp")
    df_raw.sort_index(inplace=True)
    df_feat = prepare_features(df_raw)
    target  = make_target(df_raw, df_feat.index)

    valid_mask = target.notna()
    df_feat = df_feat.loc[valid_mask]
    target  = target.loc[valid_mask]

    # Splits
    train_mask = df_feat.index < "2022-01-01"
    val_mask   = (df_feat.index >= "2022-01-01") & (df_feat.index < "2023-01-01")
    test_mask  = df_feat.index >= "2023-01-01"

    X_tr_raw = df_feat.loc[train_mask].values
    y_tr_raw = target.loc[train_mask].values
    X_va_raw = df_feat.loc[val_mask].values
    y_va_raw = target.loc[val_mask].values
    X_te_raw = df_feat.loc[test_mask].values
    y_te_raw = target.loc[test_mask].values

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_raw)
    X_va_sc = scaler.transform(X_va_raw)
    X_te_sc = scaler.transform(X_te_raw)

    with open(seed_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    X_train, y_train = create_sequences(X_tr_sc, y_tr_raw)
    X_val,   y_val   = create_sequences(X_va_sc, y_va_raw)
    X_test,  y_test  = create_sequences(X_te_sc, y_te_raw)

    model   = build_lstm_model(X_train.shape[2])
    history = train_model(model, X_train, y_train, X_val, y_val)

    torch.save(model.state_dict(), seed_dir / "trained_lstm_model.pt")

    metrics, _, _ = evaluate_model(model, X_test, y_test)

    result = {
        "seed"          : seed,
        "epochs_run"    : len(history["train_loss"]),
        "best_val_acc"  : round(max(history["val_acc"]), 4),
        "accuracy"      : round(metrics["accuracy"], 4),
        "precision"     : round(metrics["precision"], 4),
        "recall"        : round(metrics["recall"], 4),
        "f1_score"      : round(metrics["f1_score"], 4),
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"  Seed {seed} — accuracy={result['accuracy']:.4f}  epochs={result['epochs_run']}")
    return result


def main():
    print(f"LSTM Multi-Seed Runner — seeds={SEEDS}")
    print(f"Device: {DEVICE}\n")

    all_results = []
    for seed in SEEDS:
        result = run_seed(seed)
        all_results.append(result)

    # Aggregate
    accs = np.array([r["accuracy"] for r in all_results])
    mean = float(accs.mean())
    std  = float(accs.std(ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=len(accs) - 1))
    margin = t_crit * std / np.sqrt(len(accs))

    print(f"\n{'='*50}")
    print("LSTM AGGREGATE RESULTS")
    print(f"{'='*50}")
    for r in all_results:
        print(f"  seed={r['seed']}: accuracy={r['accuracy']:.4f}  epochs={r['epochs_run']}")
    print(f"\n  Mean accuracy : {mean:.4f} ± {std:.4f}")
    print(f"  95% CI        : [{mean-margin:.4f}, {mean+margin:.4f}]")

    output = {
        "model"         : "LSTM Baseline (PyTorch)",
        "seeds"         : SEEDS,
        "per_seed"      : all_results,
        "mean_accuracy" : round(mean, 4),
        "std_accuracy"  : round(std, 4),
        "ci_95_lower"   : round(mean - margin, 4),
        "ci_95_upper"   : round(mean + margin, 4),
        "n_seeds"       : len(SEEDS),
    }
    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved → {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
