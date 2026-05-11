"""Build a daily LLM-text factor from parsed broker reports.

For each stock we average the parsed scores within a trailing window
(default 5 trading days, matching report cadence) and exponentially decay
older reports so fresh views dominate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.logger import get_logger

log = get_logger(__name__)


def build_sentiment_factor(
    parsed: pd.DataFrame,
    universe: list[str],
    trade_dates: pd.DatetimeIndex,
    half_life_days: float = 5.0,
) -> pd.DataFrame:
    """Aggregate per-stock LLM signal into a (date, code) wide frame.

    Parameters
    ----------
    parsed
        Output of :meth:`ReportParser.parse_dataframe`; needs columns
        ``ts_code, report_date, score, earn_expect, target_pr``.
    universe
        Codes to include as columns (missing values are NaN).
    trade_dates
        Calendar of trade dates to use as the index.
    half_life_days
        Exponential decay half-life applied to older reports.
    """
    if parsed.empty:
        return pd.DataFrame(index=trade_dates, columns=universe, dtype=float)
    parsed = parsed.copy()
    parsed["report_date"] = pd.to_datetime(parsed["report_date"])
    parsed = parsed.sort_values("report_date")

    # Blended raw score = 0.6 sentiment + 0.3 earn_expect + 0.1 target upside.
    parsed["blended"] = (
        0.6 * parsed["score"].fillna(0.0)
        + 0.3 * parsed["earn_expect"].fillna(0.0)
        + 0.1 * parsed["target_pr"].fillna(0.0)
    )

    # Decay factor per report at date d: 0.5 ** (Δdays / half_life_days).
    out = pd.DataFrame(index=trade_dates, columns=universe, dtype=float)
    grouped = parsed.groupby("ts_code")
    for code in universe:
        if code not in grouped.groups:
            continue
        sub = grouped.get_group(code).set_index("report_date")
        # Reindex onto trade_dates and forward-fill, with EW decay.
        for d in trade_dates:
            window = sub.loc[: pd.Timestamp(d)]
            if window.empty:
                continue
            # Use numpy arrays explicitly; Index arithmetic returns TimedeltaIndex
            # which doesn't have `.sum()` after multiplication in recent pandas.
            deltas = np.asarray(
                (pd.Timestamp(d) - window.index).total_seconds() / 86400.0,
                dtype=float,
            )
            w = np.power(0.5, deltas / max(1e-6, half_life_days))
            values = window["blended"].astype(float).to_numpy()
            num = float((values * w).sum())
            den = float(w.sum()) or 1.0
            out.loc[d, code] = num / den
    log.info("built sentiment factor: dates={}, codes={}", len(out), len(universe))
    return out
