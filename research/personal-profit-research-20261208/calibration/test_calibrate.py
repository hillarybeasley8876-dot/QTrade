"""Test temporal separation and startup fallback in the short-list estimator."""

import pandas as pd

from calibrate import forecast


def test_forecast_excludes_later_prices_and_delayed_evidence():
    dates = pd.bdate_range("2025-01-01", periods=80)
    frame = pd.DataFrame([
        {
            "signal_session": day,
            "entry_session": dates[offset + 1],
            "signal_offset": offset,
            "label_endpoint": offset + 6,
            "budget": 2500,
            "vol20": rank / 100,
            "rank": rank,
            "instrument": f"SH{rank:06}",
            "label_cny": (rank - 10) * 3,
            "label_known_at": pd.NaT,
        }
        for offset, day in enumerate(dates[:-1])
        for rank in range(1, 21)
    ])
    frame["label_known_at"] = pd.to_datetime(frame["label_known_at"], utc=True)
    result = forecast(frame.copy())
    assert not result[50]["expected_cny"]
    assert len(result[60]["expected_cny"]) == 20
    assert result[60]["rescored_head"] != result[60]["original_head"]
    perturbed = frame.copy()
    perturbed.loc[perturbed["signal_offset"] >= 40, "label_cny"] = 12_000
    assert forecast(perturbed)[60] == result[60]
    delayed = frame.copy()
    delayed.loc[delayed["signal_offset"] < 40, "label_known_at"] = pd.Timestamp("2026-01-01", tz="UTC")
    assert not forecast(delayed)[60]["expected_cny"]
