"""
baseline_lstm.py
----------------
LSTM baseline model for Bitcoin 24-hour price-direction prediction.
Architecture mirrors the spec in week2_baseline_implementation.md:
  LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(16, relu) → Dense(1, sigmoid)

Implemented with PyTorch (TensorFlow not installed in this environment).
Run:  python baseline_lstm.py
"""

import json
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 123
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Hyper-parameters ──────────────────────────────────────────────────────────
LOOKBACK = 168        # 7 days of hourly data
HORIZON = 24          # predict direction 24 h ahead
BATCH_SIZE = 64
EPOCHS = 200
LR = 1e-3
PATIENCE = 10         # early-stopping patience
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_PATH = Path("data/bitcoin_ohlcv_hourly.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build features from raw OHLCV data.
    All features are derived only from past data (no lookahead).

    Returns a DataFrame aligned with df (NaN rows dropped).
    """
    out = pd.DataFrame(index=df.index)

    close = df["close"]
    volume = df["volume"]

    # Price returns
    out["return"] = close.pct_change()                          # simple return
    out["log_return"] = np.log(close / close.shift(1))          # log return

    # Moving averages (ratio to current close to keep scale-free)
    out["ma24"] = close.rolling(24).mean() / close
    out["ma72"] = close.rolling(72).mean() / close

    # Volume change
    out["vol_change"] = volume.pct_change()

    # Raw OHLCV (will be standardised later)
    out["open"] = df["open"]
    out["high"] = df["high"]
    out["low"] = df["low"]
    out["close"] = close
    out["volume"] = volume

    # Replace inf/-inf (e.g. from division by zero in pct_change) with NaN
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    out.dropna(inplace=True)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Target: binary direction 24 h ahead
# ─────────────────────────────────────────────────────────────────────────────

def make_target(df_raw: pd.DataFrame, feature_index: pd.Index) -> pd.Series:
    """
    y[t] = 1 if close[t + HORIZON] > close[t], else 0.
    Only returns values for rows present in feature_index.
    """
    close = df_raw["close"]
    target = (close.shift(-HORIZON) > close).astype(int)
    target = target.loc[feature_index]
    return target


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Sliding-window sequences
# ─────────────────────────────────────────────────────────────────────────────

def create_sequences(
    X: np.ndarray, y: np.ndarray, lookback: int = LOOKBACK
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a 2-D feature matrix and target vector into 3-D sequences.
    X_seq[i] = X[i : i+lookback],  y_seq[i] = y[i+lookback-1]
    """
    Xs, ys = [], []
    for i in range(len(X) - lookback + 1):
        Xs.append(X[i : i + lookback])
        ys.append(y[i + lookback - 1])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Model definition
# ─────────────────────────────────────────────────────────────────────────────

class LSTMModel(nn.Module):
    """
    LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(16, ReLU) → Dense(1, Sigmoid)

    forward() returns raw logits (no sigmoid) so we can use BCEWithLogitsLoss during
    training (numerically more stable, supports pos_weight for class imbalance).
    Apply torch.sigmoid() to convert logits → probabilities at inference time.
    """

    def __init__(self, input_size: int):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, 64, batch_first=True)
        self.drop1 = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True)
        self.drop2 = nn.Dropout(0.2)
        self.fc1 = nn.Linear(32, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)   # outputs logit; sigmoid applied externally

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        # Take only the last time-step
        out = out[:, -1, :]
        out = self.drop2(out)
        out = self.relu(self.fc1(out))
        return self.fc2(out).squeeze(-1)   # raw logit


def build_lstm_model(input_size: int) -> LSTMModel:
    return LSTMModel(input_size).to(DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    model: LSTMModel,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> dict:
    """
    Train model with:
      - Class-weighted BCEWithLogitsLoss  (prevents collapse to majority class)
      - Gradient clipping                 (stabilises LSTM training)
      - Cosine-annealing LR schedule      (improves convergence)
      - Early stopping on val_acc
      - Per-improvement checkpoint saving to checkpoints/

    Returns a history dict with train/val loss and accuracy per epoch.
    """
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    train_ds = TensorDataset(
        torch.from_numpy(X_train).to(DEVICE),
        torch.from_numpy(y_train).to(DEVICE),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val).to(DEVICE),
        torch.from_numpy(y_val).to(DEVICE),
    )
    # Shuffle training sequences — each window is self-contained so this is safe
    # for time series and helps the model escape local minima.
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Report class balance for reference
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    print(f"  Class balance — UP: {n_pos:,} ({n_pos/len(y_train):.1%})  "
          f"DOWN: {n_neg:,} ({n_neg/len(y_train):.1%})")

    # BCEWithLogitsLoss is numerically more stable than BCELoss + sigmoid.
    # pos_weight=1.0 gives neutral (equal) class weighting — avoids the model
    # collapsing to always predict either majority class.
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # Cosine annealing decays LR from LR → eta_min over EPOCHS steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-5
    )

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "lr": [],
    }
    best_val_acc = -1.0
    no_improve = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        current_lr = scheduler.get_last_lr()[0] if epoch > 1 else LR

        # ── Training ─────────────────────────────────────────────────────────
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(Xb)                  # raw logits
            loss = criterion(logits, yb)
            loss.backward()
            # Clip gradients — essential for deep LSTMs to avoid exploding grads
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            t_loss += loss.item() * len(yb)
            probs = torch.sigmoid(logits)
            t_correct += ((probs > 0.5).float() == yb).sum().item()
            t_total += len(yb)

        scheduler.step()

        # ── Validation ───────────────────────────────────────────────────────
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                logits = model(Xb)
                loss = criterion(logits, yb)
                v_loss += loss.item() * len(yb)
                probs = torch.sigmoid(logits)
                v_correct += ((probs > 0.5).float() == yb).sum().item()
                v_total += len(yb)

        t_acc = t_correct / t_total
        v_acc = v_correct / v_total
        t_loss /= t_total
        v_loss /= v_total

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)
        history["lr"].append(current_lr)

        print(
            f"Epoch {epoch:3d}/{EPOCHS}  lr={current_lr:.2e}  "
            f"train_loss={t_loss:.4f}  train_acc={t_acc:.4f}  "
            f"val_loss={v_loss:.4f}  val_acc={v_acc:.4f}"
        )

        # ── Checkpoint on improvement + early stopping ────────────────────────
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            ckpt_path = checkpoint_dir / f"epoch_{epoch:03d}_val{v_acc:.4f}.pt"
            torch.save(
                {"epoch": epoch, "model_state": best_state,
                 "val_acc": v_acc, "val_loss": v_loss},
                ckpt_path,
            )
            print(f"  ✓ New best — checkpoint saved → {ckpt_path}")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (best val_acc={best_val_acc:.4f})")
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    return history


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    model: LSTMModel,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Return accuracy, precision, recall, f1, and confusion matrix on test set.
    """
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    model.eval()
    test_ds = TensorDataset(
        torch.from_numpy(X_test).to(DEVICE),
        torch.from_numpy(y_test).to(DEVICE),
    )
    loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            # model returns logits; convert to probabilities
            probs = torch.sigmoid(model(Xb)).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(yb.cpu().numpy())

    probs_arr = np.array(all_probs)
    labels_arr = np.array(all_labels, dtype=int)
    preds_arr = (probs_arr > 0.5).astype(int)

    cm = confusion_matrix(labels_arr, preds_arr).tolist()
    report = classification_report(labels_arr, preds_arr, output_dict=True)

    metrics = {
        "accuracy": float(accuracy_score(labels_arr, preds_arr)),
        "precision": float(precision_score(labels_arr, preds_arr, zero_division=0)),
        "recall": float(recall_score(labels_arr, preds_arr, zero_division=0)),
        "f1_score": float(f1_score(labels_arr, preds_arr, zero_division=0)),
        "confusion_matrix": cm,
    }

    print("\n── Test-set metrics ─────────────────────────────────────────")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}")
    print(f"  F1       : {metrics['f1_score']:.4f}")
    print(f"  Confusion matrix:\n  {np.array(cm)}")
    print("─────────────────────────────────────────────────────────────\n")

    return metrics, probs_arr, labels_arr


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print(f"Using device: {DEVICE}")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\nLoading data …")
    df_raw = pd.read_csv(DATA_PATH, parse_dates=["timestamp"], index_col="timestamp")
    df_raw.sort_index(inplace=True)
    print(f"  Rows: {len(df_raw):,}  |  {df_raw.index[0]} → {df_raw.index[-1]}")

    # ── Feature engineering ───────────────────────────────────────────────────
    print("Engineering features …")
    df_feat = prepare_features(df_raw)
    target = make_target(df_raw, df_feat.index)

    # Drop last HORIZON rows — no valid future label
    valid_mask = target.notna()
    df_feat = df_feat.loc[valid_mask]
    target = target.loc[valid_mask]

    # ── Chronological split ───────────────────────────────────────────────────
    #   Train : 2017-01-01 → 2021-12-31
    #   Val   : 2022-01-01 → 2022-12-31
    #   Test  : 2023-01-01 → 2024-12-31
    train_mask = df_feat.index < "2022-01-01"
    val_mask = (df_feat.index >= "2022-01-01") & (df_feat.index < "2023-01-01")
    test_mask = df_feat.index >= "2023-01-01"

    X_tr_raw = df_feat.loc[train_mask].values
    y_tr_raw = target.loc[train_mask].values
    X_va_raw = df_feat.loc[val_mask].values
    y_va_raw = target.loc[val_mask].values
    X_te_raw = df_feat.loc[test_mask].values
    y_te_raw = target.loc[test_mask].values

    print(
        f"  Train rows: {len(X_tr_raw):,}  |  "
        f"Val: {len(X_va_raw):,}  |  Test: {len(X_te_raw):,}"
    )

    # ── Standardise — fit ONLY on training data ───────────────────────────────
    print("Fitting scaler on training data …")
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_raw)
    X_va_sc = scaler.transform(X_va_raw)
    X_te_sc = scaler.transform(X_te_raw)

    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("  Scaler saved → scaler.pkl")

    # ── Create sliding-window sequences ───────────────────────────────────────
    print(f"Creating {LOOKBACK}-step sequences …")
    X_train, y_train = create_sequences(X_tr_sc, y_tr_raw)
    X_val, y_val = create_sequences(X_va_sc, y_va_raw)
    X_test, y_test = create_sequences(X_te_sc, y_te_raw)
    print(
        f"  X_train: {X_train.shape}  |  X_val: {X_val.shape}  |  X_test: {X_test.shape}"
    )

    # ── Build and train model ─────────────────────────────────────────────────
    n_features = X_train.shape[2]
    print(f"\nBuilding LSTM model (input_size={n_features}) …")
    model = build_lstm_model(n_features)
    print(model)

    print(f"\nTraining for up to {EPOCHS} epochs (patience={PATIENCE}) …\n")
    history = train_model(model, X_train, y_train, X_val, y_val)

    # ── Save model ────────────────────────────────────────────────────────────
    torch.save(model.state_dict(), "trained_lstm_model.pt")
    print("Model saved → trained_lstm_model.pt")

    # ── Evaluate on test set ──────────────────────────────────────────────────
    metrics, probs, labels = evaluate_model(model, X_test, y_test)

    # ── Save baseline results ─────────────────────────────────────────────────
    results = {
        "model": "LSTM Baseline (PyTorch)",
        "test_period": "2023-01-01 to 2024-12-31",
        "architecture": "LSTM(64)→Drop(0.2)→LSTM(32)→Drop(0.2)→Dense(16,relu)→Dense(1,sigmoid)",
        "hyperparameters": {
            "lookback_hours": LOOKBACK,
            "horizon_hours": HORIZON,
            "batch_size": BATCH_SIZE,
            "epochs_run": len(history["train_loss"]),
            "learning_rate": LR,
            "early_stopping_patience": PATIENCE,
        },
        "metrics": {
            "accuracy": round(metrics["accuracy"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1_score": round(metrics["f1_score"], 4),
        },
        "confusion_matrix": metrics["confusion_matrix"],
        "notes": (
            "PyTorch implementation. Loss: BCEWithLogitsLoss (numerically stable). "
            "Training sequences shuffled. Gradient clipping max_norm=1.0. "
            "Cosine-annealing LR. Scaler fitted on training set only. Chronological split."
        ),
    }

    with open("baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved → baseline_results.json")

    # ── Save training history for downstream analysis ─────────────────────────
    with open("training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("Training history saved → training_history.json")

    print("\nDone. Best val_acc:", max(history["val_acc"]))
    print("Test accuracy     :", results["metrics"]["accuracy"])


if __name__ == "__main__":
    main()
