"""
memory/similarity_memory.py
---------------------------
Memory Type 3: Similarity-Based Regime Matching

Computes a feature vector from the current 7-day OHLCV window and finds the
top-K most similar historical windows using cosine similarity. Injects what
actually happened in the 24 hours following those analogous windows.

Feature vector (7 components, all scale-free):
  1. 7-day return (%)
  2. 24-hour return (%)
  3. Hourly volatility (std of log-returns)
  4. Volume trend (second-half vs first-half mean ratio)
  5. High-low range / close  (normalised range)
  6. Close vs 7-day SMA ratio
  7. Last-24h volume vs 7-day mean volume ratio

Reproducibility notes:
- numpy.random seed fixed at module level (SEED = 42) — only used for tie-breaking
- TOP_K and LOOKBACK_HOURS are fixed constants
- Cosine similarity computed with sklearn; formula documented in paper appendix
- All matched windows (start date, feature distance, actual outcome) logged in output
- Source: data/bitcoin_ohlcv_hourly.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

OHLCV_PATH   = Path("data/bitcoin_ohlcv_hourly.csv")
LOOKBACK_HOURS = 168   # 7 days — must match baseline
HORIZON_HOURS  = 24    # prediction horizon
TOP_K          = 5     # number of analogous windows to surface
MIN_HISTORY_HOURS = LOOKBACK_HOURS + HORIZON_HOURS  # need at least this much data before a candidate

np.random.seed(42)  # documented seed for reproducibility


# ── Feature extraction ────────────────────────────────────────────────────────

def _extract_features(window: pd.DataFrame) -> np.ndarray | None:
    """
    Extract a 7-dimensional feature vector from a LOOKBACK_HOURS window.
    Returns None if data is insufficient or contains NaN/inf.
    """
    if len(window) < 24:
        return None

    close  = window["close"].values
    volume = window["volume"].values

    ret_7d   = (close[-1] - close[0]) / close[0] if close[0] != 0 else 0
    ret_24h  = (close[-1] - close[-24]) / close[-24] if len(close) >= 24 and close[-24] != 0 else 0

    log_rets = np.log(close[1:] / close[:-1])
    volatility = float(np.std(log_rets)) if len(log_rets) > 0 else 0

    mid = len(volume) // 2
    vol_trend = (volume[mid:].mean() / volume[:mid].mean() - 1) if volume[:mid].mean() > 0 else 0

    hl_range = (window["high"].max() - window["low"].min()) / close[-1] if close[-1] != 0 else 0
    sma_ratio = close.mean() / close[-1] if close[-1] != 0 else 1

    vol_24h_ratio = volume[-24:].mean() / volume.mean() if volume.mean() > 0 and len(volume) >= 24 else 1

    vec = np.array([ret_7d, ret_24h, volatility, vol_trend, hl_range, sma_ratio, vol_24h_ratio],
                   dtype=np.float32)

    if not np.all(np.isfinite(vec)):
        return None
    return vec


def _actual_direction(df: pd.DataFrame, window_end_idx: int) -> str | None:
    """Return UP/DOWN based on close price HORIZON_HOURS after window_end_idx."""
    future_idx = window_end_idx + HORIZON_HOURS
    if future_idx >= len(df):
        return None
    current_close = df.iloc[window_end_idx]["close"]
    future_close  = df.iloc[future_idx]["close"]
    return "UP" if future_close > current_close else "DOWN"


# ── Pre-compute historical feature matrix ─────────────────────────────────────

_cache: dict = {}   # module-level cache so we only build the matrix once per run

def _build_historical_matrix(df: pd.DataFrame) -> tuple:
    """
    Slide a LOOKBACK_HOURS window over the entire dataset and compute features
    for every valid position. Returns (feature_matrix, end_indices, timestamps).
    """
    if "matrix" in _cache:
        return _cache["matrix"], _cache["indices"], _cache["timestamps"]

    features, indices, timestamps = [], [], []
    for i in range(LOOKBACK_HOURS, len(df) - HORIZON_HOURS):
        window = df.iloc[i - LOOKBACK_HOURS : i]
        vec = _extract_features(window)
        if vec is not None:
            features.append(vec)
            indices.append(i - 1)           # index of last row in window
            timestamps.append(df.index[i - 1])

    matrix = np.vstack(features)
    _cache["matrix"] = matrix
    _cache["indices"] = indices
    _cache["timestamps"] = timestamps
    return matrix, indices, timestamps


# ── Main memory builder ────────────────────────────────────────────────────────

def build_memory(ts: pd.Timestamp, df: pd.DataFrame = None, **kwargs) -> str:
    """
    Build similarity memory string for injection into the LLM prompt.

    Parameters
    ----------
    ts : prediction timestamp
    df : full OHLCV DataFrame (loaded once by caller for efficiency)

    Returns
    -------
    str : formatted memory block
    """
    if df is None:
        df = pd.read_csv(OHLCV_PATH, parse_dates=["timestamp"], index_col="timestamp")
        df.sort_index(inplace=True)

    ts_naive = ts.tz_localize(None) if ts.tzinfo else ts

    # Locate prediction point in index
    try:
        pos = df.index.get_loc(ts)
    except KeyError:
        idx = df.index.get_indexer([ts], method="nearest")[0]
        pos = idx

    if pos < LOOKBACK_HOURS:
        return "── Similarity Memory ──\nInsufficient history for similarity search.\n───"

    # Feature vector for the current window
    current_window = df.iloc[pos - LOOKBACK_HOURS : pos]
    current_vec    = _extract_features(current_window)
    if current_vec is None:
        return "── Similarity Memory ──\nCould not extract features for current window.\n───"

    # Historical matrix (excluding future of current ts to prevent lookahead)
    hist_df = df[df.index < ts]
    if len(hist_df) < MIN_HISTORY_HOURS:
        return "── Similarity Memory ──\nInsufficient historical data for similarity search.\n───"

    hist_matrix, hist_indices, hist_timestamps = _build_historical_matrix(hist_df)

    # Cosine similarity between current vec and all historical vecs
    sims = cosine_similarity(current_vec.reshape(1, -1), hist_matrix)[0]

    # Top-K most similar (excluding the very recent past — 30-day buffer)
    buffer_ts = ts - pd.Timedelta(days=30)
    valid_mask = np.array([t < buffer_ts for t in hist_timestamps])
    if valid_mask.sum() < TOP_K:
        return "── Similarity Memory ──\nNot enough historical data outside buffer for similarity search.\n───"

    sims_filtered = np.where(valid_mask, sims, -1)
    top_k_idx = np.argsort(sims_filtered)[-TOP_K:][::-1]

    lines = [
        "── Similarity Memory ──────────────────────────────────────",
        f"Top {TOP_K} most similar historical 7-day windows (cosine similarity on price/volume features):",
        f"Features: [7d-return, 24h-return, volatility, vol-trend, hl-range, sma-ratio, vol-24h-ratio]",
        f"Current  : [{', '.join(f'{v:+.3f}' for v in current_vec)}]",
        "",
    ]

    outcomes = {"UP": 0, "DOWN": 0}
    for rank, k in enumerate(top_k_idx, 1):
        hist_pos   = hist_indices[k]
        hist_ts    = hist_timestamps[k]
        hist_vec   = hist_matrix[k]
        sim_score  = float(sims[k])
        outcome    = _actual_direction(hist_df.reset_index(drop=False), hist_pos)

        if outcome:
            outcomes[outcome] += 1

        outcome_str = outcome if outcome else "unknown"
        lines.append(
            f"  #{rank} | {pd.Timestamp(hist_ts).strftime('%Y-%m-%d')} | "
            f"sim={sim_score:.3f} | "
            f"vec=[{', '.join(f'{v:+.3f}' for v in hist_vec)}] | "
            f"24h outcome: {outcome_str}"
        )

    # Aggregate signal
    total = outcomes["UP"] + outcomes["DOWN"]
    if total > 0:
        up_pct = outcomes["UP"] / total * 100
        lines += [
            "",
            f"Historical signal: {outcomes['UP']}/{total} similar windows were followed by UP "
            f"({up_pct:.0f}% UP, {100-up_pct:.0f}% DOWN)",
        ]

    lines.append("───────────────────────────────────────────────────────────")
    return "\n".join(lines)
