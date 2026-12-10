import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.free_shared_market_csv import FIELDS, parse_table, table


class FreeSharedMarketCSVTests(unittest.TestCase):
    day = "20261130"
    row = "000001.SZ,20261130,12.17,12.32,12.12,12.22,12.23,-0.01,-0.0818,1701124.72,2077842.93727"

    def data(self, *rows):
        return ("\n".join([FIELDS["daily_kline"], *rows]) + "\n").encode()

    def test_rejects_duplicate_stale_and_invalid_prices(self):
        for rows in [(self.row, self.row), (self.row.replace(self.day, "20261127"),),
                     (self.row.replace("12.32", "11.00"),), (self.row.replace("12.22", "NaN"),)]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                parse_table(self.data(*rows), "daily_kline", self.day)

    def test_completes_partial_download_and_checks_receipt_on_reuse(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "daily_kline-20261130.csv"
            data = self.data(self.row)
            path.write_bytes(data)
            with patch("urllib.request.urlopen", return_value=BytesIO(data)) as fetch:
                self.assertEqual(table(root, "daily_kline", self.day)["000001.SZ"]["close"], "12.22")
                table(root, "daily_kline", self.day)
                fetch.assert_called_once()
            receipt = json.loads(path.with_suffix(".json").read_bytes())
            self.assertEqual(receipt["sha256"], hashlib.sha256(data).hexdigest())
            path.write_bytes(data + b"\n")
            with self.assertRaisesRegex(ValueError, "archived source changed"):
                table(root, "daily_kline", self.day)
