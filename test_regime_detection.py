"""
test_regime_detection.py
------------------------
Task 14: Test LLM regime detection on 6 known ground-truth transitions.

Each transition is tested at 4 time points:
  -30 days  → should say INTACT
    0 days  → should say TRANSITIONING or NEW_REGIME
  +30 days  → should confirm new regime
  +60 days  → should say INTACT in new regime

Total: 6 transitions × 4 points = 24 API calls (~$1-2)

Outputs:
  results/regime_detection_results.csv
  results/detection_evidence_review.csv

Run:
    source ~/.zshenv && python test_regime_detection.py
"""

import json
import time
from pathlib import Path

import pandas as pd
import numpy as np

from regime_detection import (
    detect_regime_change,
    get_regime_at_date,
    load_data,
    prepare_detection_context,
    RATE_LIMIT_S,
)

# ── Ground truth transitions (from week1_data_collection.md) ──────────────────
GROUND_TRUTH_TRANSITIONS = [
    {
        "date"       : "2018-02-01",
        "from_regime": "Retail Mania 2017",
        "to_regime"  : "Crypto Winter",
        "trigger"    : "Market crash after ATH, regulatory FUD, ICO collapse",
    },
    {
        "date"       : "2019-04-01",
        "from_regime": "Crypto Winter",
        "to_regime"  : "Institutional Accumulation",
        "trigger"    : "Slow recovery, Bakkt announcement, Grayscale accumulation",
    },
    {
        "date"       : "2020-03-01",
        "from_regime": "Institutional Accumulation",
        "to_regime"  : "COVID Liquidity Era",
        "trigger"    : "COVID crash (-50% in one day), followed by massive QE recovery",
    },
    {
        "date"       : "2021-05-01",
        "from_regime": "COVID Liquidity Era",
        "to_regime"  : "El Salvador and Mature Market",
        "trigger"    : "China mining ban, institutional maturity, nation-state adoption",
    },
    {
        "date"       : "2021-12-01",
        "from_regime": "El Salvador and Mature Market",
        "to_regime"  : "Macro Bear Market",
        "trigger"    : "Fed tightening cycle begins, risk-off sentiment",
    },
    {
        "date"       : "2022-12-01",
        "from_regime": "Macro Bear Market",
        "to_regime"  : "ETF Anticipation and Approval",
        "trigger"    : "FTX collapse + capitulation bottom, BlackRock ETF filing",
    },
]

TEST_OFFSETS_DAYS = [-30, 0, 30, 60]   # days from transition date

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
OUTPUT_CSV   = RESULTS_DIR / "regime_detection_results.csv"
EVIDENCE_CSV = RESULTS_DIR / "detection_evidence_review.csv"


# ── Testing loop ──────────────────────────────────────────────────────────────

def run_transition_test(transition: dict, df, news_df, regimes_df,
                        completed_keys: set) -> list:
    transition_date = pd.Timestamp(transition["date"])
    results = []

    for offset in TEST_OFFSETS_DAYS:
        test_date = transition_date + pd.Timedelta(days=offset)
        key = f"{transition['to_regime']}|{offset}"

        if key in completed_keys:
            print(f"  [{transition['to_regime'][:30]:30s} | {offset:+4d}d] Already done — skipping")
            continue

        # Use the "believed" current regime = what was the labeled regime just
        # BEFORE this test point (i.e. the from_regime for pre-transition tests)
        if offset < 0:
            # Before transition: regime is from_regime
            believed_regime_name = transition["from_regime"]
            # Find it in regimes_df
            believed_regime = regimes_df[
                regimes_df["regime_name"] == believed_regime_name
            ].iloc[0].to_dict() if not regimes_df[
                regimes_df["regime_name"] == believed_regime_name
            ].empty else get_regime_at_date(test_date, regimes_df)
        else:
            # At/after transition: feed the NEW regime as the "current believed"
            # to see if it confirms or detects differently
            believed_regime = get_regime_at_date(test_date, regimes_df)
            if believed_regime is None:
                believed_regime = regimes_df[
                    regimes_df["regime_name"] == transition["to_regime"]
                ].iloc[0].to_dict()

        if believed_regime is None:
            print(f"  WARNING: No regime found for {test_date} — skipping")
            continue

        context = prepare_detection_context(test_date, believed_regime, df, news_df)
        detection = detect_regime_change(context)

        # Ground truth: what regime was actually active at this date?
        actual_regime = get_regime_at_date(test_date, regimes_df)
        actual_name   = actual_regime["regime_name"] if actual_regime else "Unknown"

        # Was detection correct?
        if offset < 0:
            # Should be INTACT
            correct = detection["regime_status"] == "INTACT"
        elif offset == 0:
            # Should be TRANSITIONING or NEW_REGIME
            correct = detection["regime_status"] in ("TRANSITIONING", "NEW_REGIME")
        else:
            # Should be INTACT (settled into new regime)
            correct = detection["regime_status"] == "INTACT"

        row = {
            "transition_to"       : transition["to_regime"],
            "transition_from"     : transition["from_regime"],
            "transition_date"     : transition["date"],
            "trigger"             : transition["trigger"],
            "test_date"           : test_date.strftime("%Y-%m-%d"),
            "days_from_transition": offset,
            "believed_regime"     : believed_regime["regime_name"],
            "actual_regime"       : actual_name,
            "regime_status"       : detection["regime_status"],
            "confidence"          : detection["confidence"],
            "detected_regime"     : detection["detected_regime"],
            "llm_transition_date" : detection["transition_date"],
            "evidence"            : " | ".join(detection["evidence"]),
            "new_characteristics" : detection["new_characteristics"],
            "correct"             : correct,
            "raw_response"        : detection["raw_response"],
        }

        results.append(row)

        status_str = detection["regime_status"] or "PARSE_ERROR"
        correct_str = "✓" if correct else "✗"
        print(f"  [{transition['to_regime'][:30]:30s} | {offset:+4d}d] "
              f"{status_str:14s} conf={detection['confidence'] or '?':>3}  {correct_str}")

        time.sleep(RATE_LIMIT_S)

    return results


def main():
    print("=" * 65)
    print("Week 5 — Task 14: Regime Detection on Known Transitions")
    print(f"Transitions: {len(GROUND_TRUTH_TRANSITIONS)} × {len(TEST_OFFSETS_DAYS)} points = "
          f"{len(GROUND_TRUTH_TRANSITIONS) * len(TEST_OFFSETS_DAYS)} API calls")
    print("=" * 65)

    df, news_df, regimes_df = load_data()

    # Resume support
    completed_keys = set()
    existing_rows  = []
    if OUTPUT_CSV.exists():
        existing_df   = pd.read_csv(OUTPUT_CSV)
        existing_rows = existing_df.to_dict("records")
        completed_keys = {
            f"{r['transition_to']}|{r['days_from_transition']}"
            for r in existing_rows
        }
        print(f"Resuming — {len(completed_keys)} tests already done.\n")

    all_results = list(existing_rows)

    for transition in GROUND_TRUTH_TRANSITIONS:
        print(f"\n── {transition['to_regime']} (transition: {transition['date']}) ──")
        new_rows = run_transition_test(transition, df, news_df, regimes_df, completed_keys)
        all_results.extend(new_rows)

        # Save incrementally
        pd.DataFrame(all_results).to_csv(OUTPUT_CSV, index=False)

    results_df = pd.DataFrame(all_results)

    # ── Metrics ───────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("DETECTION METRICS")
    print(f"{'='*65}")

    at_transition  = results_df[results_df["days_from_transition"] == 0]
    before         = results_df[results_df["days_from_transition"] == -30]
    after          = results_df[results_df["days_from_transition"] >= 30]

    detection_rate = float(at_transition["correct"].mean()) if len(at_transition) else 0
    fp_rate        = float((before["regime_status"] == "NEW_REGIME").mean()) if len(before) else 0
    confirm_rate   = float(after["correct"].mean()) if len(after) else 0
    overall_acc    = float(results_df["correct"].mean()) if len(results_df) else 0

    # Detection lag: difference between LLM estimated date and actual transition date
    lags = []
    for _, row in at_transition.iterrows():
        if pd.notna(row["llm_transition_date"]) and row["llm_transition_date"]:
            try:
                actual  = pd.Timestamp(row["transition_date"])
                est     = pd.Timestamp(row["llm_transition_date"])
                lags.append(abs((est - actual).days))
            except Exception:
                pass

    avg_lag = float(np.mean(lags)) if lags else None

    print(f"  Detection rate at transition (offset=0) : {detection_rate:.1%}  ({at_transition['correct'].sum()}/{len(at_transition)})")
    print(f"  False positive rate (offset=-30)        : {fp_rate:.1%}")
    print(f"  Confirmation rate (offset=+30/+60)      : {confirm_rate:.1%}")
    print(f"  Overall accuracy across all 24 tests    : {overall_acc:.1%}")
    if avg_lag is not None:
        print(f"  Avg detection lag (days from truth)     : {avg_lag:.1f}")

    # Per-transition breakdown
    print(f"\n  Per-transition results:")
    for _, grp in results_df.groupby("transition_to"):
        acc = grp["correct"].mean()
        n   = len(grp)
        print(f"    {grp.iloc[0]['transition_to'][:40]:40s}: {acc:.1%}  ({grp['correct'].sum()}/{n})")

    # ── Evidence review export ────────────────────────────────────────────────
    categories = []
    for _, row in results_df.iterrows():
        if row["days_from_transition"] == 0 and row["correct"]:
            categories.append("correct_detection")
        elif row["days_from_transition"] == 0 and not row["correct"]:
            categories.append("missed_detection")
        elif row["days_from_transition"] == -30 and row["regime_status"] == "NEW_REGIME":
            categories.append("false_alarm")
        elif row["days_from_transition"] >= 30 and row["correct"]:
            categories.append("correct_confirmation")
        else:
            categories.append("other")

    results_df["category"] = categories
    evidence_df = results_df[[
        "transition_to", "test_date", "days_from_transition",
        "regime_status", "confidence", "evidence", "correct", "category"
    ]].copy()
    evidence_df.to_csv(EVIDENCE_CSV, index=False)

    # ── Save metrics JSON ─────────────────────────────────────────────────────
    metrics = {
        "detection_rate_at_transition": round(detection_rate, 4),
        "false_positive_rate"         : round(fp_rate, 4),
        "confirmation_rate"           : round(confirm_rate, 4),
        "overall_accuracy"            : round(overall_acc, 4),
        "avg_detection_lag_days"      : round(avg_lag, 1) if avg_lag else None,
        "n_detected_at_transition"    : int(at_transition["correct"].sum()),
        "n_transitions_tested"        : len(GROUND_TRUTH_TRANSITIONS),
    }
    with open(RESULTS_DIR / "llm_detection_metrics.json", "w") as f:
        import json
        json.dump(metrics, f, indent=2)

    print(f"\n  Saved → {OUTPUT_CSV}")
    print(f"  Saved → {EVIDENCE_CSV}")
    print(f"  Saved → {RESULTS_DIR / 'llm_detection_metrics.json'}")


if __name__ == "__main__":
    main()
