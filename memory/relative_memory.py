"""
memory/relative_memory.py
--------------------------
Memory Type 4: Relative Memory (Rolling Feedback)

The most novel memory type. After each prediction, the LLM's prediction and
actual outcome are stored. For every subsequent prediction, a structured
performance summary is injected — giving the model awareness of:

  1. Recent accuracy (last N predictions)
  2. Where it has been systematically right or wrong (by direction)
  3. Conditions under which its confidence was well/poorly calibrated
  4. A rolling log of the last RECENT_LOG predictions

This creates a self-correcting feedback loop that mimics how a human analyst
would update their strategy based on recent track record.

Reproducibility notes:
- State is stored in a plain Python list passed by reference from the caller
- WINDOW_SIZE and RECENT_LOG are fixed constants documented below
- All state injected into prompt is logged verbatim alongside each prediction
- No randomness — fully deterministic given same prediction sequence
"""

import pandas as pd

# ── Constants (document in paper) ─────────────────────────────────────────────
WINDOW_SIZE = 20   # rolling window for accuracy stats
RECENT_LOG  = 7    # number of most recent predictions shown verbatim in prompt


def build_memory(ts: pd.Timestamp, history: list, **kwargs) -> str:
    """
    Build relative memory string for injection into the LLM prompt.

    Parameters
    ----------
    ts      : current prediction timestamp (unused in logic, kept for API consistency)
    history : list of past prediction dicts, each containing:
                {
                  'timestamp'  : str,
                  'prediction' : 'UP' | 'DOWN',
                  'actual'     : 'UP' | 'DOWN',
                  'correct'    : bool,
                  'confidence' : int | None,
                }
              Caller appends to this list after each prediction.

    Returns
    -------
    str : formatted memory block
    """
    if not history:
        return (
            "── Relative Memory ────────────────────────────────────────\n"
            "No prior predictions yet — this is your first prediction.\n"
            "───────────────────────────────────────────────────────────"
        )

    # ── Rolling window stats ──────────────────────────────────────────────────
    window = [h for h in history if h.get("correct") is not None][-WINDOW_SIZE:]
    n = len(window)

    if n == 0:
        return (
            "── Relative Memory ────────────────────────────────────────\n"
            "No completed predictions with known outcomes yet.\n"
            "───────────────────────────────────────────────────────────"
        )

    overall_acc = sum(h["correct"] for h in window) / n

    # Direction breakdown
    up_preds   = [h for h in window if h.get("prediction") == "UP"]
    down_preds = [h for h in window if h.get("prediction") == "DOWN"]
    up_acc     = sum(h["correct"] for h in up_preds)   / len(up_preds)   if up_preds   else None
    down_acc   = sum(h["correct"] for h in down_preds) / len(down_preds) if down_preds else None

    # Confidence calibration (high vs low confidence)
    high_conf = [h for h in window if (h.get("confidence") or 0) >= 70]
    low_conf  = [h for h in window if (h.get("confidence") or 0) <  70]
    high_conf_acc = sum(h["correct"] for h in high_conf) / len(high_conf) if high_conf else None
    low_conf_acc  = sum(h["correct"] for h in low_conf)  / len(low_conf)  if low_conf  else None

    # Streak: how many correct/incorrect in a row at the end
    streak_val = 1
    streak_correct = window[-1]["correct"]
    for h in reversed(window[:-1]):
        if h["correct"] == streak_correct:
            streak_val += 1
        else:
            break
    streak_desc = (
        f"{streak_val} correct in a row" if streak_correct
        else f"{streak_val} incorrect in a row"
    )

    # ── Recent log (last RECENT_LOG predictions) ──────────────────────────────
    recent = window[-RECENT_LOG:]

    lines = [
        "── Relative Memory ────────────────────────────────────────",
        f"Rolling performance (last {n} predictions):",
        f"  Overall accuracy     : {overall_acc:.1%}",
    ]

    if up_acc is not None:
        lines.append(f"  When predicted UP    : {up_acc:.1%} correct ({len(up_preds)} predictions)")
    if down_acc is not None:
        lines.append(f"  When predicted DOWN  : {down_acc:.1%} correct ({len(down_preds)} predictions)")
    if high_conf_acc is not None:
        lines.append(f"  High confidence (≥70%): {high_conf_acc:.1%} correct ({len(high_conf)} predictions)")
    if low_conf_acc is not None:
        lines.append(f"  Low confidence (<70%) : {low_conf_acc:.1%} correct ({len(low_conf)} predictions)")

    lines.append(f"  Current streak       : {streak_desc}")

    # Bias warning
    if up_acc is not None and down_acc is not None:
        if up_acc - down_acc > 0.15:
            lines.append("  ⚠ You are significantly more accurate on UP predictions — consider UP bias.")
        elif down_acc - up_acc > 0.15:
            lines.append("  ⚠ You are significantly more accurate on DOWN predictions — consider DOWN bias.")

    # Overconfidence warning
    if high_conf_acc is not None and high_conf_acc < 0.50 and len(high_conf) >= 5:
        lines.append("  ⚠ High-confidence predictions are not more accurate — you may be overconfident.")

    lines += ["", f"Last {len(recent)} predictions:"]
    for h in recent:
        ts_str  = pd.Timestamp(h["timestamp"]).strftime("%Y-%m-%d")
        pred    = h.get("prediction", "?")
        actual  = h.get("actual", "?")
        conf    = h.get("confidence")
        correct = "✓" if h.get("correct") else "✗"
        conf_str = f" (conf={conf}%)" if conf is not None else ""
        lines.append(f"  {ts_str} | predicted {pred}{conf_str} | actual {actual} | {correct}")

    lines.append("───────────────────────────────────────────────────────────")
    return "\n".join(lines)


def update_history(history: list, prediction_record: dict) -> None:
    """
    Append a completed prediction record to the rolling history.

    Parameters
    ----------
    history           : the shared list modified in-place
    prediction_record : dict with keys: timestamp, prediction, actual, correct, confidence
    """
    history.append(prediction_record)
