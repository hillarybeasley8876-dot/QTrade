import json
import os
from datetime import date, datetime, timezone
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from collect_etf import quoted_price, yahoo_rows
from collect_tencent_quotes import parse_batch, write_json
from verify_frozen_inputs import market_inputs
from verify_settled_books import p4_fees, top20_fee, update_position


ROOT = Path(os.environ.get("QTRADE_FREE_CLOSE_FIXTURE", Path(__file__).resolve().parents[2] / "docs/evidence/p08-20261130/free-shared-v1"))
DAY = date(2026, 11, 30)
OBSERVED = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)


def quote_line(**overrides):
    fields = [""] * 88
    rows = {
        1: "*ST娴嬭瘯", 2: "603398", 3: "4.80", 4: "4.36", 5: "4.80", 6: "1000", 30: "20261130161440",
        33: "4.80", 34: "4.79", 35: "4.80/1000/480000", 36: "1000", 47: "4.80", 48: "3.92", 82: "CNY",
    }
    rows.update({int(key): value for key, value in overrides.items()})
    for index, value in rows.items():
        fields[index] = value
    return ('v_sh603398="' + "~".join(fields) + '";\r\n').encode("gb18030")


def parse(body):
    return parse_batch(body, ["SH603398", "SZ000022"], DAY, OBSERVED, "raw/test", "test")


class TencentQuoteTest(TestCase):
    def test_trade_name_units_and_explicit_limits(self):
        row = parse(quote_line())["SH603398"]
        self.assertEqual((row["quote_state"], row["tradestatus"], row["is_st"]), ("OBSERVED_TRADE", "1", "1"))
        self.assertEqual((row["limit_up"], row["limit_down"], row["volume_shares_rounded"], row["amount_cny"]),
                         ("4.80", "3.92", 100000, "480000"))

    def test_inactive_and_absent_do_not_imply_suspension(self):
        rows = parse(quote_line(**{"6": "0", "30": "20261130090000"}))
        self.assertEqual(rows["SH603398"]["quote_state"], "NO_TRADE_OR_INACTIVE_UNKNOWN")
        self.assertEqual(rows["SZ000022"]["quote_state"], "UNAVAILABLE")
        for row in rows.values():
            self.assertIsNone(row["is_st"])
            self.assertIsNone(row["tradestatus"])

    def test_stale_or_future_quote_cannot_be_used(self):
        for stamp in ("20261127161440", "20261130220000"):
            row = parse(quote_line(**{"30": stamp}))["SH603398"]
            self.assertEqual(row["quote_state"], "WRONG_SESSION_OR_FUTURE")

    def test_invalid_price_or_duplicate_symbol_fails(self):
        row = parse(quote_line(**{"33": "4.79"}))["SH603398"]
        self.assertEqual(row["quote_state"], "INCONSISTENT_OHLC")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse(quote_line() + quote_line())

    def test_keep_existing_evidence_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            write_json(path, {"old": 1})
            with self.assertRaises(FileExistsError):
                write_json(path, {"new": 1})
            self.assertEqual(json.loads(path.read_bytes()), {"old": 1})


class PortfolioTest(TestCase):
    def test_fee_components_and_position_updates(self):
        self.assertEqual(top20_fee(D("19.64") * 6700, False), D("105.27"))
        self.assertEqual(top20_fee(D("69.00") * 700, True), D("62.79"))
        fees = p4_fees(D("2405.202"), {"commission_rate": ".0005", "minimum_commission_cny": "5",
                       "additional_regulatory_rate": "0", "transfer_rate": ".00001",
                       "sell_stamp_rate": ".0005"}, True)
        self.assertEqual(fees["total"], D("5.02"))
        position = {"SH600613": 400}
        update_position(position, "SH600613", 400, False)
        self.assertEqual(position, {})

    def test_float_precision_for_three_digit_etf_quote(self):
        self.assertEqual(quoted_price(D("4.183000087738037")), D("4.183"))
        with self.assertRaisesRegex(ValueError, "precision"):
            quoted_price(D("4.18303"))


@skipUnless(ROOT.is_dir(), "Requires the archived 2026-11-30 shared-market fixture")
class PreservedEvidenceTest(TestCase):
    def test_yahoo_exact_volume_and_no_events(self):
        bundle = json.loads((ROOT / "etf/yahoo-daily.json").read_bytes(), parse_float=D)
        prior = date(2026, 11, 27)
        rows = yahoo_rows(bundle, prior, DAY)
        self.assertEqual(rows[prior]["volume"], 3028034519)
        self.assertEqual(rows[DAY]["volume"], 3181654185)
        self.assertEqual(rows[DAY]["adjustment_ratio"], rows[prior]["adjustment_ratio"])
        bundle["chart"]["result"][0]["events"] = {"dividends": {"example": {"amount": D(".05")}}}
        with self.assertRaisesRegex(ValueError, "distribution"):
            yahoo_rows(bundle, prior, DAY)

    def test_all_raw_batches_and_frozen_market_candidates_replay(self):
        report, market = market_inputs(ROOT)
        self.assertEqual((report["stock_price_checks"], report["observed_stocks"], report["st_stocks"]), (13015, 2603, 104))
        self.assertEqual(report["top20_ranked_unheld_candidates"], ["SH603358", "SH603976"])
        self.assertEqual(report["p4_ranked_entry_prefix"], ["SH603358", "SH603668", "SZ002811"])
        self.assertEqual(len(report["required_symbols"]), 26)
        self.assertNotIn("SZ000022", market)
