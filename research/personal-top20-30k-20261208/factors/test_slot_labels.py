import unittest

import numpy as np
import pandas as pd

from slot_labels import evaluation_inputs, fee, lots_affordable, slot_outcomes


class SlotLabelsTest(unittest.TestCase):
    def test_fee_floor_and_price_affordability(self):
        self.assertAlmostEqual(fee(np.array([6000.]), selling=False)[0], 5.06)
        self.assertAlmostEqual(fee(np.array([6000.]), selling=True)[0], 8.06)
        np.testing.assert_array_equal(lots_affordable(np.array([59.94, 60.0, 20.0]), 6000), [1, 0, 2])
        np.testing.assert_array_equal(lots_affordable(np.array([.01, np.nan]), 10), [5, np.nan])

    def test_no_fill_unknown_blocked_and_closed_are_distinct(self):
        signals = pd.DataFrame({
            'signal_raw_close': [60., 10., 10., 10., 10., 10., 10.],
            'entry_open': [np.nan, 10., np.nan, 10., 10., 11.1, 10.],
            'entry_limit_up': [np.nan, 10., np.nan, 11., 11., 11.2, 11.],
            'entry_raw_valid': [False, True, False, True, True, True, True],
            'entry_list_state': ['UNKNOWN', 'LISTED', 'UNKNOWN', 'LISTED', 'LISTED', 'LISTED', 'LISTED'],
            'entry_tradestatus': ['UNKNOWN', '1', 'UNKNOWN', '1', '1', '1', '1'],
            'entry_is_st': ['UNKNOWN', '0', 'UNKNOWN', '0', '0', '0', '0'],
            'entry_buy_block': [np.nan, 1., np.nan, 0., 0., 0., 0.],
            'entry_capacity': [np.nan, 1000., np.nan, 1000., 1000., 1000., 1000.],
            'exit_open': [11.] * 7,
            'exit_limit_down': [9., 9., 9., 11., 9., 9., 9.],
            'exit_raw_valid': [True] * 7,
            'exit_list_state': ['LISTED'] * 7,
            'exit_tradestatus': ['1'] * 7,
            'exit_sell_block': [0., 0., 0., 1., 0., 0., 0.],
            'exit_capacity': [1000.] * 7,
            'action_clear': [True, True, True, True, False, True, True],
            'etf_window_return': [.01] * 7,
            'mature': [True] * 7,
        })
        slots = slot_outcomes(signals, budget=6000, slip_bp=5)
        self.assertEqual(list(slots.status), ['BUY_OVER_BUDGET', 'BUY_LIMITED', 'BUY_UNKNOWN', 'EXIT_BLOCKED',
                                             'ACTION_UNKNOWN', 'BUY_GAP', 'CLOSED'])
        self.assertEqual(list(slots.net_cny.iloc[:2]), [0., 0.])
        self.assertTrue(np.isnan(slots.net_cny.iloc[2]))
        self.assertAlmostEqual(slots.entered_shares.iloc[6], 500.)
        self.assertAlmostEqual(slots.net_cny.iloc[6], (5497.25 - 5 - .05 - 2.75) - (5002.50 + 5 + .05))
        self.assertAlmostEqual(slots.etf_cny.iloc[6], slots.buy_cost_cny.iloc[6] * .01)
        self.assertTrue(np.isnan(slots.net_cny.iloc[3]))
        self.assertGreater(slots.buy_cost_cny.iloc[3], 0.)

    def test_horizon_uses_opening_prices_and_requires_unchanged_continuous_basis(self):
        dates = pd.date_range('2025-01-02', periods=7, freq='B').strftime('%Y-%m-%d').tolist()
        signals = pd.DataFrame({'signal_session': [dates[0]], 'instrument': ['SH600001'],
                                'signal_raw_close': [10.]})
        clock = pd.DataFrame({'signal_session': [dates[0]], 'entry_session': [dates[1]],
                              'h3_exit_session': [dates[4]], 'h5_exit_session': [dates[6]]})
        quotes = pd.DataFrame({'date': dates, 'instrument': 'SH600001', 'open': np.arange(10., 17.),
                               'factor': [1., 1., 1., 1., 1., 1.05, 1.], 'raw_valid': True,
                               'adjustment_valid': True, 'list_state': 'LISTED', 'tradestatus': '1',
                               'is_st': '0', 'limit_up': 20., 'limit_down': 1., 'buy_block': 0.,
                               'sell_block': 0., 'capacity': 5000.})
        etf_open = pd.Series(np.arange(4., 11.), index=dates)
        inputs_h3 = evaluation_inputs(signals, clock, quotes, etf_open, 3)
        self.assertEqual(inputs_h3.iloc[0].entry_open, 11.)
        self.assertEqual(inputs_h3.iloc[0].exit_open, 14.)
        self.assertTrue(inputs_h3.iloc[0].action_clear)
        self.assertAlmostEqual(inputs_h3.iloc[0].etf_window_return, 8. / 5. - 1.)
        self.assertFalse(evaluation_inputs(signals, clock, quotes, etf_open, 5).iloc[0].action_clear)


if __name__ == '__main__':
    unittest.main()
