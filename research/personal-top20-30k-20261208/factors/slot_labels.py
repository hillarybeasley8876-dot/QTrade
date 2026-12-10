"""Compute single-slot proxy labels from the already bound opening-price inputs."""

import numpy as np
import pandas as pd


def fee(notional, selling):
    def fen(value):
        return np.floor(value * 100 + 0.5000000001) / 100

    commission = fen(np.maximum(notional * 0.0005, 5.0))
    transfer = fen(notional * 0.00001)
    return commission + transfer + (fen(notional * 0.0005) if selling else 0.0)


def lots_affordable(price, budget):
    price = np.asarray(price, dtype=float)
    known = np.isfinite(price) & (price > 0)
    lot_price = np.where(known, price * 100, np.inf)
    lower = np.zeros(price.shape, dtype=np.int64)
    upper = np.floor(budget / lot_price).astype(np.int64)
    lot_price = np.where(known, lot_price, 0.0)
    while np.any(lower < upper):
        middle = (lower + upper + 1) // 2
        gross = middle * lot_price
        fits = gross + fee(gross, selling=False) <= budget
        lower = np.where(fits, middle, lower)
        upper = np.where(fits, upper, np.maximum(lower, middle - 1))
    return np.where(known, lower, np.nan)


def positive(values):
    return values.gt(0) & np.isfinite(values)


def evaluation_inputs(signals, clock, quotes, etf_open, horizon):
    quotes = quotes.loc[quotes['instrument'].isin(signals['instrument'])].sort_values(['instrument', 'date']).copy()
    day_position = {day: i for i, day in enumerate(sorted(quotes['date'].unique()))}
    quotes['position'] = quotes['date'].map(day_position)
    groups = quotes.groupby('instrument', sort=False)
    previous = groups['factor'].shift()
    observed_basis = positive(quotes['factor']) & quotes['adjustment_valid'].eq(True)
    discontinuous = ~np.isclose(quotes['factor'], previous, atol=1e-8, rtol=0)
    missing_day = quotes['position'].sub(groups['position'].shift()).ne(1)
    quotes['basis_invalid_count'] = (~observed_basis).groupby(quotes['instrument']).cumsum()
    quotes['basis_break_count'] = (discontinuous | missing_day).groupby(quotes['instrument']).cumsum()
    quotes['basis_observed'] = observed_basis
    planned = signals.merge(clock, on='signal_session', validate='many_to_one', how='left')
    planned = planned.rename(columns={f'h{horizon}_exit_session': 'exit_session'})
    shared = ['instrument', 'date', 'open', 'raw_valid', 'list_state', 'tradestatus', 'capacity',
              'basis_invalid_count', 'basis_break_count', 'basis_observed']
    for endpoint, fields in (('entry', ['limit_up', 'buy_block', 'is_st']),
                             ('exit', ['limit_down', 'sell_block'])):
        with_names = {name: f'{endpoint}_{name}' for name in shared[1:] + fields}
        with_names['date'] = f'{endpoint}_session'
        endpoint_quotes = quotes[shared + fields].rename(columns=with_names)
        planned = planned.merge(endpoint_quotes, on=['instrument', f'{endpoint}_session'], how='left',
                                validate='many_to_one')
    planned['action_clear'] = (planned['entry_basis_observed'].eq(True) & planned['exit_basis_observed'].eq(True)
                               & planned['entry_basis_invalid_count'].eq(planned['exit_basis_invalid_count'])
                               & planned['entry_basis_break_count'].eq(planned['exit_basis_break_count']))
    planned['mature'] = planned['entry_session'].notna() & planned['exit_session'].notna()
    etf_entry = planned['entry_session'].map(etf_open)
    etf_exit = planned['exit_session'].map(etf_open)
    planned['etf_window_return'] = etf_exit.where(positive(etf_exit)) / etf_entry.where(positive(etf_entry)) - 1
    return planned


def slot_outcomes(rows, *, budget, slip_bp):
    """Pending or constrained positions keep their proxy P&L unknown."""
    slip = slip_bp / 10_000
    entry_open, exit_open = rows['entry_open'], rows['exit_open']
    buy_price, sell_price = entry_open * (1 + slip), exit_open * (1 - slip)
    planned = lots_affordable(rows['signal_raw_close'] * (1 + slip), budget)
    capacity_lots = np.floor(rows['entry_capacity'].clip(lower=0) / 100)
    entered = np.minimum(np.minimum(planned, lots_affordable(buy_price, budget)), capacity_lots) * 100

    entry_suspended = rows['entry_list_state'].eq('LISTED') & rows['entry_tradestatus'].eq('0')
    entry_observed = (rows['entry_raw_valid'].eq(True) & rows['entry_list_state'].eq('LISTED')
                      & rows['entry_tradestatus'].eq('1') & positive(entry_open)
                      & positive(rows['entry_limit_up']) & rows['entry_buy_block'].notna()
                      & rows['entry_capacity'].notna())
    upper_hit = entry_open.ge(rows['entry_limit_up'] - .005)
    entry_limited = entry_observed & (upper_hit | rows['entry_is_st'].eq('1'))
    gap_too_large = entry_open.gt(rows['signal_raw_close'].mul(1.10).add(1e-9))
    buy_conditions = [np.isnan(planned), planned == 0, entry_suspended, entry_limited,
                      ~entry_observed | rows['entry_buy_block'].ne(0), gap_too_large, entered == 0]
    buy_status = ['SIGNAL_UNKNOWN', 'BUY_OVER_BUDGET', 'BUY_SUSPENDED', 'BUY_LIMITED',
                  'BUY_UNKNOWN', 'BUY_GAP', 'BUY_CAPACITY_OR_CASH']

    exit_suspended = rows['exit_list_state'].eq('LISTED') & rows['exit_tradestatus'].eq('0')
    exit_observed = (rows['exit_raw_valid'].eq(True) & rows['exit_list_state'].eq('LISTED')
                     & rows['exit_tradestatus'].eq('1') & positive(exit_open)
                     & positive(rows['exit_limit_down']) & rows['exit_sell_block'].notna()
                     & rows['exit_capacity'].notna())
    exit_blocked = (exit_suspended | (exit_observed & (exit_open.le(rows['exit_limit_down'] + .005)
                    | rows['exit_sell_block'].ne(0) | rows['exit_capacity'].lt(entered))))
    buy_code = np.select(buy_conditions, buy_status, default='ENTERED')
    state = np.select([~rows['mature'].eq(True), buy_code != 'ENTERED', exit_blocked, ~exit_observed,
                       ~rows['action_clear'].eq(True)],
                      ['IMMATURE', buy_code, 'EXIT_BLOCKED', 'EXIT_UNKNOWN', 'ACTION_UNKNOWN'], default='CLOSED')
    known_no_fill = np.isin(state, ['BUY_OVER_BUDGET', 'BUY_SUSPENDED', 'BUY_LIMITED', 'BUY_GAP',
                                   'BUY_CAPACITY_OR_CASH'])
    entry_known = rows['mature'].eq(True) & (buy_code == 'ENTERED')
    buy_notional, sell_notional = entered * buy_price, entered * sell_price
    buy_cost = buy_notional.add(fee(buy_notional, selling=False))
    sell_received = sell_notional.sub(fee(sell_notional, selling=True))
    return pd.DataFrame({
        'status': state,
        'planned_shares': planned * 100,
        'entered_shares': entered.where(entry_known).mask(known_no_fill, 0.0),
        'buy_cost_cny': buy_cost.where(entry_known).mask(known_no_fill, 0.0),
        'net_cny': sell_received.sub(buy_cost).where(state == 'CLOSED').mask(known_no_fill, 0.0),
        'etf_cny': buy_cost.mul(rows['etf_window_return']).where(entry_known).mask(known_no_fill, 0.0),
    }, index=rows.index)
