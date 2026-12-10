"""Confirm the complete prior window, causal cutoff and explicit unknown state."""

import numpy as np
import pandas as pd
import pytest

from run_personal_beta_trial import BetaCheck, beta_from_prices, paired_lots


def opens(returns):
    return np.r_[100, 100 * np.cumprod(1 + np.array(returns))]


def test_beta_uses_exactly_sixty_returns():
    benchmark_returns = np.linspace(-0.015, 0.02, 60)
    benchmark = opens(benchmark_returns)
    assert beta_from_prices(opens(1.75 * benchmark_returns), benchmark) == pytest.approx(1.75)
    assert beta_from_prices(benchmark, benchmark) == 1
    assert beta_from_prices(benchmark[1:], benchmark) is None
    assert beta_from_prices(benchmark, np.ones(61)) is None
    broken = benchmark.copy()
    broken[1] = np.nan
    assert beta_from_prices(broken, benchmark) is None


def test_window_ignores_execution_prices_and_preserves_unknown():
    calendar = pd.bdate_range("2024-01-02", periods=65).strftime("%Y-%m-%d").tolist()
    returns = np.linspace(-0.02, 0.03, 64)
    benchmark = pd.Series(opens(returns), index=calendar)
    stock = pd.DataFrame({"H": opens(2 * returns), "L": opens(0.5 * returns)}, index=calendar)
    lookup = BetaCheck(calendar, stock, benchmark)
    signal, execution = calendar[61:63]
    known = lookup("H", signal, execution)
    assert known["state"] == "ABOVE_ONE" and known["blocked"] is True
    assert known["first_open_session"] == calendar[1]
    assert known["last_open_session"] == signal
    assert lookup("L", signal, execution)["state"] == "AT_MOST_ONE"
    stock.loc[execution, "H"] = 1e12
    benchmark.loc[execution] = 0.00001
    assert lookup("H", signal, execution) == known
    stock.loc[calendar[32], "H"] = np.nan
    missing = lookup("H", signal, execution)
    assert missing["state"] == "UNKNOWN" and missing["beta"] is None and missing["blocked"] is False
    assert lookup("NOT_IN_PREPARATION", signal, execution)["state"] == "UNKNOWN"
    with pytest.raises(ValueError, match="DECISION_CLOCK"):
        lookup("H", execution, execution)


def test_etf_pairs_only_known_lots_at_exact_entry_and_exit():
    entry, exit_ = "2025-01-02", "2025-01-09"
    rows = [
        {"entry_session": entry, "exit_session": exit_, "entry_cost_cny": "3000", "net_price_fee_pnl_cny": "220"},
        {"entry_session": entry, "exit_session": "2025-01-10", "entry_cost_cny": "5000", "net_price_fee_pnl_cny": "15"},
        {"entry_session": entry, "exit_session": exit_, "entry_cost_cny": "3000", "net_price_fee_pnl_cny": None},
    ]
    benchmark = paired_lots(rows, pd.Series({entry: 4, exit_: 4.2}))
    assert benchmark["paired_closed_lots"] == 1
    assert benchmark["available_closed_lots"] == 3
    assert benchmark["same_notional_and_open_times_zero_friction_etf_pnl_cny"] == pytest.approx(150)
    assert benchmark["net_stock_less_gross_etf_cny"] == pytest.approx(70)
