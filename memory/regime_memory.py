"""
memory/regime_memory.py
-----------------------
Memory Type 1: Regime Memory (Standard)

Injects the current labeled market regime and its characteristics into the
prompt. Also surfaces the most relevant past regime for comparison.

Reproducibility notes:
- Fully deterministic — no randomness, no API calls
- Memory context is logged verbatim alongside each prediction
- Regime labels sourced from: data/bitcoin_regimes.csv
"""

import pandas as pd
from pathlib import Path

REGIMES_PATH = Path("data/bitcoin_regimes.csv")

# Curated regime descriptions for richer prompt context
REGIME_DETAILS = {
    "Pre-Mania Accumulation": {
        "characteristics": "Steady climb from $1k to $4k; retail awareness building, low volatility, thin volume.",
        "dominant_force": "Early adopters and miners accumulating.",
        "typical_pattern": "Slow grind upward with shallow pullbacks.",
    },
    "Retail Mania 2017": {
        "characteristics": "Parabolic run to $20k; ICO boom, social media FOMO, extreme retail speculation.",
        "dominant_force": "Retail investors via Coinbase, Robinhood.",
        "typical_pattern": "Rapid pumps followed by sharp corrections; news-driven moves.",
    },
    "Crypto Winter": {
        "characteristics": "~85% drawdown from ATH; exchange hacks, regulatory crackdowns, capitulation.",
        "dominant_force": "Forced selling, miner capitulation.",
        "typical_pattern": "Slow bleed with occasional relief rallies that fail.",
    },
    "Institutional Accumulation": {
        "characteristics": "Quiet recovery; Bakkt launch, Grayscale buying, derivatives infrastructure.",
        "dominant_force": "Institutional and OTC desk accumulation.",
        "typical_pattern": "Range-bound for months before breakout; volume spikes on good news.",
    },
    "COVID Liquidity Era": {
        "characteristics": "Macro-correlated rally; unprecedented monetary stimulus, PayPal adoption, institutional treasuries.",
        "dominant_force": "Macro funds treating BTC as inflation hedge.",
        "typical_pattern": "Strong correlation with equities; sharp dips bought aggressively.",
    },
    "El Salvador and Mature Market": {
        "characteristics": "Nation-state adoption, Bitcoin futures ETF launch, new ATH of $69k.",
        "dominant_force": "Institutional futures traders, sovereign demand.",
        "typical_pattern": "High volatility; leverage-driven liquidation cascades.",
    },
    "Macro Bear Market": {
        "characteristics": "Fed tightening cycle; Luna/LUNA collapse, Celsius, 3AC, Voyager, FTX failures.",
        "dominant_force": "Contagion-driven forced selling, credit unwinding.",
        "typical_pattern": "Cascading failures trigger sudden drops; dead-cat bounces.",
    },
    "ETF Anticipation and Approval": {
        "characteristics": "Recovery from FTX lows; BlackRock ETF filing, spot ETF approval Jan 2024, 2024 halving.",
        "dominant_force": "ETF inflows, halving cycle anticipation, retail re-entry.",
        "typical_pattern": "Strong trend with periodic profit-taking; news catalysts dominate.",
    },
}

# Map each regime to the most analogous past regime for comparison
ANALOGOUS_REGIMES = {
    "Pre-Mania Accumulation"       : None,
    "Retail Mania 2017"            : None,
    "Crypto Winter"                : "Macro Bear Market",
    "Institutional Accumulation"   : "ETF Anticipation and Approval",
    "COVID Liquidity Era"          : "El Salvador and Mature Market",
    "El Salvador and Mature Market": "COVID Liquidity Era",
    "Macro Bear Market"            : "Crypto Winter",
    "ETF Anticipation and Approval": "Institutional Accumulation",
}


def _load_regimes() -> pd.DataFrame:
    df = pd.read_csv(REGIMES_PATH, parse_dates=["start_date", "end_date"])
    return df


def get_current_regime(ts: pd.Timestamp, regimes_df: pd.DataFrame) -> dict | None:
    """Return the regime row for the given timestamp, or None if not found."""
    ts_naive = ts.tz_localize(None) if ts.tzinfo else ts
    for _, row in regimes_df.iterrows():
        if row["start_date"] <= ts_naive <= row["end_date"]:
            return row.to_dict()
    return None


def build_memory(ts: pd.Timestamp, **kwargs) -> str:
    """
    Build regime memory string for injection into the LLM prompt.

    Parameters
    ----------
    ts : prediction timestamp

    Returns
    -------
    str : formatted memory block
    """
    regimes_df = _load_regimes()
    current = get_current_regime(ts, regimes_df)

    if current is None:
        return "Current market regime: Unknown (no label available for this date)."

    name = current["regime_name"]
    details = REGIME_DETAILS.get(name, {})
    analogous_name = ANALOGOUS_REGIMES.get(name)

    lines = [
        "── Regime Memory ──────────────────────────────────────────",
        f"Current regime : {name}",
        f"Period         : {current['start_date'].date()} → {current['end_date'].date()}",
        f"Description    : {current['description']}",
    ]
    if details:
        lines += [
            f"Characteristics: {details.get('characteristics', '')}",
            f"Dominant force : {details.get('dominant_force', '')}",
            f"Typical pattern: {details.get('typical_pattern', '')}",
        ]

    if analogous_name:
        analogous_details = REGIME_DETAILS.get(analogous_name, {})
        lines += [
            "",
            f"Most analogous past regime: {analogous_name}",
            f"  Pattern then: {analogous_details.get('typical_pattern', 'N/A')}",
            f"  Key lesson  : Price behaviour in {analogous_name} may repeat — adjust confidence accordingly.",
        ]

    lines.append("───────────────────────────────────────────────────────────")
    return "\n".join(lines)
