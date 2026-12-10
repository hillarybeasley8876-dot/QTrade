import unittest

import numpy as np
import pandas as pd

from prepare_panel import build_clock, build_features, join_quotes


class PreparePanelTest(unittest.TestCase):
    def setUp(self):
        self.days = pd.date_range('2025-01-02', periods=23, freq='B').strftime('%Y-%m-%d').tolist()
        self.raw = pd.DataFrame({'date': self.days, 'instrument': 'SH600001', 'hfq_close': np.arange(10., 33.),
                                 'amount': [100.] * 20 + [200., 100., 100.], 'close': np.arange(10., 33.),
                                 'hfq_open': np.arange(10., 33.), 'adjustment_valid': True,
                                 'raw_valid': True, 'tradestatus': '1'})
        self.daily = self.raw[['date', 'instrument', 'hfq_open', 'adjustment_valid', 'raw_valid',
                               'tradestatus']].assign(score_eligible=True, candidate=True, is_st='0',
                                                      initial_listing=False)

    def test_next_open_horizons_and_purge_cutoff(self):
        clock = build_clock(self.days, self.days[0], self.days[7], self.days[7])
        self.assertEqual(clock.iloc[0].tolist(), [self.days[0], self.days[1], self.days[4], self.days[6]])
        self.assertEqual(clock.iloc[1].h5_exit_session, self.days[7])
        self.assertTrue(pd.isna(clock.iloc[2].h5_exit_session))
        self.assertTrue(pd.isna(clock.iloc[-1].entry_session))

    def test_features_consume_today_and_past_and_no_future(self):
        original = self.raw.copy()
        self.raw.loc[21:, ['amount', 'hfq_close']] *= 100
        panel = build_features(join_quotes(self.daily, self.raw), self.days)
        expected = build_features(join_quotes(self.daily, original), self.days)
        pd.testing.assert_frame_equal(panel.iloc[:21], expected.iloc[:21])
        self.assertAlmostEqual(panel.iloc[20].r20, 2.)
        self.assertAlmostEqual(panel.iloc[20].r5, 30 / 25 - 1)
        self.assertAlmostEqual(panel.iloc[20].log_amount_ratio20, np.log(2.))

    def test_unverified_close_and_bad_join_fail_closed(self):
        self.raw.loc[18, 'raw_valid'] = False
        self.daily.loc[18, 'raw_valid'] = False
        panel = build_features(join_quotes(self.daily, self.raw), self.days)
        self.assertTrue(np.isnan(panel.iloc[18].r1))
        self.assertTrue(np.isnan(panel.iloc[21].r3))
        self.assertTrue(np.isnan(panel.iloc[20].vol20))
        self.assertTrue(np.isnan(panel.iloc[20].log_amount_ratio20))
        with self.assertRaisesRegex(ValueError, 'Frozen quote key mismatch'):
            join_quotes(self.daily.iloc[1:], self.raw)
        with self.assertRaisesRegex(ValueError, 'Frozen control mismatch'):
            join_quotes(self.daily.assign(hfq_open=1.), self.raw)


if __name__ == '__main__':
    unittest.main()
