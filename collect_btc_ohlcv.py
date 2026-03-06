"""
Bitcoin hourly OHLCV data collection.

Primary  : Bitstamp BTC/USD — 2017-01-01 to present (supports since parameter)
Fallback : Coinbase BTC/USD — for any gaps Bitstamp misses

Fetches 1000 candles per request, iterates forward in time.
Output: data/bitcoin_ohlcv_hourly.csv
"""

import ccxt
import pandas as pd
import sys
import time
from datetime import datetime, timezone

TIMEFRAME = "1h"
LIMIT = 1000
OUTPUT = "data/bitcoin_ohlcv_hourly.csv"
ONE_HOUR_MS = 3_600_000


def fetch_ohlcv(exchange, symbol, since_ms, until_ms):
    """Paginate OHLCV data from since_ms to until_ms, 1000 candles at a time."""
    all_candles = []
    cursor = since_ms
    batch = 0

    while cursor < until_ms:
        try:
            candles = exchange.fetch_ohlcv(symbol, TIMEFRAME, since=cursor, limit=LIMIT)
        except ccxt.BaseError as e:
            msg = str(e)
            if "451" in msg or "restricted location" in msg:
                print(f"  FATAL: {exchange.id} is geo-restricted. Skipping.", file=sys.stderr)
                break
            print(f"  Retryable error: {e} — waiting 15s")
            time.sleep(15)
            continue

        if not candles:
            break

        all_candles.extend(candles)
        last_ts = candles[-1][0]
        batch += 1
        if batch % 10 == 0 or batch <= 3:
            print(f"    batch {batch:3d}: {len(candles)} candles, "
                  f"up to {pd.Timestamp(last_ts, unit='ms', tz='UTC').strftime('%Y-%m-%d %H:%M')}")

        if last_ts >= until_ms:
            break
        cursor = last_ts + ONE_HOUR_MS
        time.sleep(exchange.rateLimit / 1000)

    print(f"    total: {len(all_candles):,} candles from {exchange.id}/{symbol}")
    return all_candles


def candles_to_df(candles, source):
    df = pd.DataFrame(candles, columns=["ts_ms", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    df["source"] = source
    return df.drop(columns=["ts_ms"])


def main():
    start_dt = datetime(2017, 1, 1, tzinfo=timezone.utc)
    now_dt   = datetime.now(tz=timezone.utc)
    start_ms = int(start_dt.timestamp() * 1000)
    now_ms   = int(now_dt.timestamp() * 1000)

    frames = []

    # ── Primary: Bitstamp ────────────────────────────────────────────────────
    print("\n[1/2] Bitstamp — BTC/USD (2017-01-01 to present)")
    bitstamp = ccxt.bitstamp({"enableRateLimit": True})
    bitstamp_candles = fetch_ohlcv(bitstamp, "BTC/USD", start_ms, now_ms)
    if bitstamp_candles:
        frames.append(candles_to_df(bitstamp_candles, "bitstamp"))

    # ── Fallback: Coinbase ───────────────────────────────────────────────────
    # Only needed if Bitstamp returned fewer than expected candles
    bitstamp_count = len(bitstamp_candles) if bitstamp_candles else 0
    expected_hours = int((now_ms - start_ms) / ONE_HOUR_MS)
    coverage = bitstamp_count / expected_hours if expected_hours else 0
    print(f"\nBitstamp coverage: {bitstamp_count:,}/{expected_hours:,} hours ({coverage:.1%})")

    if coverage < 0.95:
        print("\n[2/2] Coinbase — BTC/USD (supplementing gaps)")
        coinbase = ccxt.coinbase({"enableRateLimit": True})
        coinbase_candles = fetch_ohlcv(coinbase, "BTC/USD", start_ms, now_ms)
        if coinbase_candles:
            frames.append(candles_to_df(coinbase_candles, "coinbase"))
    else:
        print("\n[2/2] Skipping Coinbase — Bitstamp coverage sufficient")

    if not frames:
        print("ERROR: No data collected.")
        return

    # ── Merge, deduplicate, sort ─────────────────────────────────────────────
    print("\nMerging sources ...")
    df = pd.concat(frames, ignore_index=True)
    # Keep bitstamp row when duplicates exist (it comes first in concat)
    df = df.sort_values(["timestamp", "source"]).drop_duplicates(subset="timestamp", keep="first")
    df = df.reset_index(drop=True)
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]

    # ── Save first (before any validation that could crash) ───────────────────
    df.to_csv(OUTPUT, index=False)
    print(f"\nSaved → {OUTPUT}  ({len(df):,} rows)")

    # ── Validation ────────────────────────────────────────────────────────────
    print("\n── Validation ───────────────────────────────────────────────────────")
    print(f"  Total rows        : {len(df):,}")
    print(f"  Date range        : {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"  Starts ≤ 2017     : {'PASS' if df['timestamp'].min().year <= 2017 else 'FAIL'}")

    ts_sorted = df["timestamp"].sort_values().reset_index(drop=True)
    diffs = ts_sorted.diff().dropna()
    one_h = pd.Timedelta("1h")
    gaps = diffs[diffs > one_h]
    # Convert Timedelta differences to integer hours
    missing_counts = (diffs[diffs > one_h].dt.total_seconds() / 3600 - 1).astype(int)
    total_missing = int(missing_counts.sum())
    if gaps.empty:
        print(f"  Missing hours     : NONE")
    else:
        print(f"  Gap segments      : {len(gaps)}")
        print(f"  Total missing hrs : {total_missing:,}")
        top_gaps = missing_counts.nlargest(5)
        for iloc_idx, n_missing in zip(top_gaps.index, top_gaps.values):
            gap_start = ts_sorted.iloc[iloc_idx - 1]
            gap_end   = ts_sorted.iloc[iloc_idx]
            print(f"    {gap_start.strftime('%Y-%m-%d %H:%M')} → "
                  f"{gap_end.strftime('%Y-%m-%d %H:%M')}  ({n_missing} missing hours)")

    zero_vol = (df["volume"] <= 0).sum()
    print(f"  Zero/neg volume   : {zero_vol} rows {'PASS' if zero_vol == 0 else 'CHECK'}")
    print(f"  Close price range : ${df['close'].min():>10,.2f} – ${df['close'].max():>10,.2f}")
    print(f"  NaN values        : {df.isnull().sum().sum()}")
    print(df.head(3).to_string(index=False))
    print("  ...")
    print(df.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
