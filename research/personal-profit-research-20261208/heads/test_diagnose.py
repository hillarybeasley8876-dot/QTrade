"""Checks for exact session maturity, raw lots and unresolved exits."""

from decimal import Decimal
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

from diagnose import NATIVE, block_interval, fees, get_lots, mature_return


from qtrade.research.personal.fees import FeeBand, FeeSchedule


class DiagnoseTests(unittest.TestCase):
    @unittest.skipUnless((NATIVE / "S1/contract.json").is_file(), "Requires the original S1 fee contract")
    def test_fee_and_lot_against_original_contract(self):
        original = json.loads((NATIVE / 'S1/contract.json').read_bytes())['fees']
        native = FeeSchedule(**{**original, 'bands': tuple(FeeBand(**band) for band in original['bands'])})
        notionals = pd.Series([27.32, 2365.182, 4972.45, 10000, 23233.72])
        for sell in (False, True):
            reference = [float(native.calculate(str(x), int(not sell), '2026-07-01')['total']) for x in notionals]
            np.testing.assert_allclose(fees(notionals, sell), reference, rtol=0, atol=1e-10)
        np.testing.assert_equal(get_lots(pd.Series([24.95, 24.96, np.nan, 50.00]), 2500).tolist(),
                                [0., 0., np.nan, 0.])
        self.assertEqual(get_lots(pd.Series([24.94, 10., 8.]), 2500).tolist(), [1., 2., 3.])

    def test_immaturity_no_fill_missing_and_changed_factor_all_distinct(self):
        keys = ['OK', 'NO_LOT', 'UNOBSERVED', 'CHANGED', 'EXIT_BLOCKED']
        stock = pd.DataFrame({'entry_observed': [True, True, False, True, True],
                              'signal_raw_close': [10., 60., 10., 10., 10.],
                              'entry_raw_open': 10., 'entry_hfq_open': 20.,
                              'entry_buy_block': 0., 'entry_capacity': 10000., 'entry_factor': 2.}, index=keys)
        exit_data = pd.DataFrame({'open': 11., 'gross_open': [22., 22., 22., 23., 22.],
                                  'factor': [2., 2., 2., 2.1, 2.], 'sell_block': [0., 0., 0., 0., 1.],
                                  'capacity': 10000., 'observed': True}, index=keys)
        quotes = pd.concat({'2026-06-10': exit_data})
        row = mature_return(stock, quotes, '2026-06-10', {5: '2026-06-10', 10: '2026-06-18'},
                            pd.Series(2500., index=keys))
        self.assertEqual(row['h5_net_status'].tolist(), ['PROXY_CLOSED', 'BUY_KNOWN_NO_FILL', 'BUY_UNKNOWN',
                                                         'ACTION_OR_FACTOR_CHANGE', 'EXIT_BLOCKED_OR_CAPACITY'])
        self.assertEqual(row['h10_net_status'].tolist(), ['IMMATURE'] * len(keys))
        self.assertTrue(row['h10_exit_hfq_open'].isna().all())
        self.assertEqual(row.at['NO_LOT', 'h5_net'], 0)
        self.assertTrue(np.isnan(row.at['EXIT_BLOCKED', 'h5_net']))
        self.assertAlmostEqual(row.at['OK', 'h5_gross'], .1)
        self.assertAlmostEqual(row.at['OK', 'h5_net'], float(Decimal('186.76') / Decimal(2500)))

    def test_short_block_sample_has_no_interval(self):
        a = pd.DataFrame({'relative': [.01, .02, .03, .04, np.nan]})
        self.assertTrue(all(np.isnan(x) for x in block_interval(a, 'relative', 3)))
        self.assertTrue(all(np.isfinite(x) for x in block_interval(a, 'relative', 2)))


if __name__ == '__main__':
    unittest.main()
