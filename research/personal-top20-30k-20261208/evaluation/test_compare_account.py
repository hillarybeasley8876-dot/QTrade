from datetime import date, timedelta
from decimal import Decimal as D
import unittest

from compare_account import EtfBook, evaluate


class BenchmarkTests(unittest.TestCase):
    def test_lagged_exposure_and_best_day(self):
        start = date(2026, 2, 1)
        etf = [{"date": str(start + timedelta(i)), "raw_open": "4", "raw_close": "4"}
               for i in range(41)]
        daily = [{"session": quote["date"], "nav_cny": 30000 + 5 * i,
                  "stock_exposure_fraction": "0.5"} for i, quote in enumerate(etf) if i]
        report, rows = evaluate(daily, etf, D(30000))
        self.assertEqual(rows[0]["matched_etf_units"], 0)
        self.assertEqual(rows[1]["matched_etf_unit_change"], 3700)
        self.assertEqual(rows[1]["matched_etf_nav_cny"], D("29992.60"))
        self.assertEqual(report["net_profit_cny"], D(200))
        self.assertEqual(report["matched_excess_cny"], D("207.40"))
        self.assertEqual(report["excess_without_best_day_cny"], D(195))
        self.assertTrue(report["economic_path_passed"])

    def test_dividends_preserve_units_and_settle_only_on_pay_date(self):
        book = EtfBook(D(0), D(4000), units=1000)
        book.settle("2026-01-19", D(0), D(4), D(4), D(4), 0)
        self.assertEqual((book.cash, book.receivable, book.nav), (D(0), D(123), D(4123)))
        book.settle("2026-01-27", D(0), D(4), D(4), D(4), 0)
        self.assertEqual((book.cash, book.receivable, book.nav), (D(123), D(0), D(4123)))

    def test_calendar_gap_is_rejected(self):
        etf = [{"date": f"2026-10-{day:02d}", "raw_open": "4", "raw_close": "4"}
               for day in (8, 9, 12, 13)]
        account = [{"session": f"2026-10-{day:02d}"} for day in (9, 13)]
        with self.assertRaises(ValueError):
            evaluate(account, etf, D(30000))


if __name__ == "__main__":
    unittest.main()
