from contextlib import closing, redirect_stdout
from datetime import date, timedelta
from decimal import Decimal as D
from hashlib import sha256
from io import StringIO
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import forward_etf as paper
import paper_reference as reference
import reconcile_paper as recovery

HAS_QLIB = importlib.util.find_spec("qlib") is not None


def sample_quote(opening="4.000", closing="4.010"):
    return {"open": opening, "close": closing, "reference": "4.000", "volume": 20_000_000, "events": []}


class ForwardTests(unittest.TestCase):
    def setUp(self):
        self.days = ["2026-12-08", "2026-12-09", "2026-12-10"]
        self.prev = {"market_day": self.days[0], "available_at": "2026-12-08T18:00:00+08:00",
                     "quotes": {s: sample_quote() for s in paper.FUNDS}}
        self.current = {"market_day": self.days[1], "previous": self.days[0],
                        "available_at": "2026-12-09T18:00:00+08:00",
                        "quotes": {s: sample_quote() for s in paper.FUNDS}}
        self.config = {"weights": paper.POLICIES["C03"]}
        self.goal = {"signal": self.days[0], "execution": self.days[1],
                     "created_at": "2026-12-08T18:10:00+08:00", "signed_units": {"sh510300": 100},
                     "market_sha256": sha256(paper.encode(self.prev).encode()).hexdigest()}

    @unittest.skipUnless(HAS_QLIB, "qlib 0.9.7 required for native settle")
    def test_native_fill_and_mark(self):
        book = paper.settle(self.config, paper.initial_portfolio(), self.prev, self.current,
                            self.goal, self.days)
        self.assertEqual(book["holdings"], {"sh510300": 100})
        self.assertEqual(book["fills"][0]["native_order_status"], "FILLED")
        self.assertEqual(book["fees_cny"], D("5"))
        self.assertEqual(book["nav_cny"], D("29995.800"))

    @unittest.skipUnless(HAS_QLIB, "qlib 0.9.7 required for native settle")
    def test_late_or_absent_targets(self):
        late = {**self.goal, "created_at": "2026-12-09T09:30:00+08:00"}
        with self.assertRaisesRegex(ValueError, "source clock"):
            paper.settle(self.config, paper.initial_portfolio(), self.prev, self.current, late, self.days)
        book = paper.settle(self.config, paper.initial_portfolio(), self.prev, self.current, None, self.days)
        self.assertEqual(book["status"], "MARK_ONLY_MISSING_PROSPECTIVE_TARGET")
        self.assertEqual(book["fills"], [])

    @unittest.skipUnless(HAS_QLIB, "qlib 0.9.7 required for native settle")
    def test_ex_cash_is_receivable_until_pay(self):
        old = paper.initial_portfolio()
        old.update(holdings={"sh510300": 100}, lots={"sh510300": [["2026-12-08", 100]]},
                   cash_cny="29600")
        event = {"record": "2026-12-08", "ex": "2026-12-09", "pay": "2026-12-10", "cash_per_unit": .1}
        self.current["quotes"]["sh510300"]["events"] = [event]
        book = paper.settle(self.config, old, self.prev, self.current, None, self.days)
        self.assertEqual(book["cash_cny"], D("29600"))
        self.assertEqual(book["receivable"][0][2], D("10"))

    def test_recovery_preserves_original_target_and_never_adds_a_missed_target(self):
        calendar = ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-07"]
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            (root / "observed").mkdir()
            observations = []
            for index, day in enumerate(calendar[:3]):
                capture = root / "captures" / day / "fixture"
                capture.mkdir(parents=True)
                sources = {}
                for symbol in paper.FUNDS:
                    for source in ("yahoo.json", "qq.json", "rights.js"):
                        name = f"{symbol}-{source}"
                        (capture / name).write_bytes(b"test")
                        sources[name] = sha256(b"test").hexdigest()
                        (capture / f"{name}.json").write_bytes(b"{}")
                        sources[f"{name}.json"] = sha256(b"{}").hexdigest()
                observed_at = calendar[2] if index == 1 else day
                observed = {"market_day": day, "previous": calendar[index - 1] if index else "2025-07-01",
                            "available_at": observed_at + "T18:00:00+08:00", "live_trading_enabled": False,
                            "quotes": {s: sample_quote() for s in paper.FUNDS}, "source_sha256": sources,
                            "sources_directory": str(capture.relative_to(root))}
                (root / "observed" / f"{day}.json").write_text(paper.encode(observed), encoding="utf-8")
                observations.append(observed)
            target = {**self.goal, "account": "C03", "signal": calendar[0], "execution": calendar[1],
                      "created_at": calendar[0] + "T18:10:00+08:00",
                      "market_sha256": sha256(paper.encode(observations[0]).encode()).hexdigest()}
            for account, weights in paper.POLICIES.items():
                config = {"account": account, "first": calendar[1], "mode": "PAPER", "source_sha256": {},
                          "live_trading_enabled": False, "broker_orders_enabled": False, "weights": weights}
                with closing(paper.account_db(root, account)) as conn, conn:
                    conn.execute("INSERT INTO config VALUES (?)", (paper.encode(config),))
                    if account == "C03":
                        conn.execute("INSERT INTO targets VALUES (?, ?)", (calendar[1], paper.encode(target)))

            capture_file = root / observations[1]["sources_directory"] / "sh510300-yahoo.json"
            capture_file.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "hashes do not agree"):
                recovery.settle(root, calendar, calendar[3])
            capture_file.write_bytes(b"test")
            self.assertEqual(recovery.observe(root, calendar, calendar[3]), calendar[1:3])
            if not HAS_QLIB:
                self.skipTest("qlib 0.9.7 required for native recovery.settle")
            recovery.settle(root, calendar, calendar[3])
            recovery.settle(root, calendar, calendar[3])

            with closing(paper.account_db(root, "C03")) as conn:
                states = [json.loads(row[0]) for row in conn.execute("SELECT payload FROM sessions ORDER BY day")]
                self.assertEqual([state["session"] for state in states], calendar[1:3])
                self.assertEqual(states[0]["observed_at"], calendar[2] + "T18:00:00+08:00")
                self.assertEqual(states[0]["holdings"], {"sh510300": 100})
                self.assertEqual(states[1]["status"], "MARK_ONLY_MISSING_PROSPECTIVE_TARGET")
                self.assertEqual(states[1]["fills"], [])
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM targets").fetchone()[0], 1)
            with closing(paper.account_db(root, "C07")) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0], 2)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM targets").fetchone()[0], 0)

    def test_checkpoints_use_only_contiguous_paired_settlements(self):
        begin = date(2025, 1, 2)
        calendar = [(begin + timedelta(days=i)).isoformat() for i in range(100)
                    if (begin + timedelta(days=i)).weekday() < 5][:61]
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()), patch.object(
                reference, "checked_calendar", return_value=calendar):
            root = Path(folder)
            (root / "observed").mkdir()
            for index, day in enumerate(calendar):
                observed = {"market_day": day, "previous": calendar[index - 1] if index else "2024-12-31",
                            "available_at": day + "T18:00:00+08:00", "quotes": {reference.CODE: sample_quote()}}
                (root / "observed" / f"{day}.json").write_text(paper.encode(observed), encoding="utf-8")
            prior = reference.read(root / "observed" / f"{calendar[0]}.json")
            cfg = {"first": calendar[1], "prior": calendar[0], "frozen_at": calendar[0] + "T18:10:00+08:00",
                   "symbol": reference.CODE, "frozen_units": 4000, "weight": ".60",
                   "source_sha256": sha256(paper.encode(prior).encode()).hexdigest()}
            (root / "reference-config.json").write_text(paper.encode(cfg), encoding="utf-8")

            def insert(account, start, stop):
                with closing(paper.account_db(root, account)) as conn, conn:
                    for index, day in enumerate(calendar[start:stop], start):
                        state = {"session": day, "mode": "PAPER", "observed_at": day + "T18:00:00+08:00",
                                 "live_trading_enabled": False, "cash_cny": "25000", "holdings": {"sh510300": 1000},
                                 "nav_cny": "27000" if index == 2 else str(30000 + index),
                                 "fees_cny": "5" if index == 1 else "0", "fills": [{}] if index == 1 else [],
                                 "rejected": {"sh510300": "TEST"} if index == 2 else {}, "risk_stopped": index >= 2,
                                 "status": "MARK_ONLY_MISSING_PROSPECTIVE_TARGET" if index == 3 else "PAPER_SETTLED"}
                        conn.execute("INSERT INTO sessions VALUES (?, ?)", (day, paper.encode(state)))

            insert("C03", 1, 61)
            insert("C07", 1, 20)
            reference.report(root)
            self.assertFalse((root / "checkpoint-20.json").exists())

            insert("C07", 20, 21)
            reference.report(root)
            initial = reference.read(root / "checkpoint-20.json")
            self.assertEqual((initial["sessions"], initial["last_session"], initial["purpose"]),
                             (20, calendar[20], "OPERATIONS"))
            self.assertFalse((root / "checkpoint-60.json").exists())

            insert("C07", 22, 61)
            with self.assertRaisesRegex(ValueError, "Unexpected paired PAPER window"):
                reference.report(root)
            self.assertFalse((root / "checkpoint-60.json").exists())
            insert("C07", 21, 22)
            reference.report(root)
            final = reference.read(root / "checkpoint-60.json")
            self.assertEqual((final["sessions"], final["last_session"], final["purpose"]),
                             (60, calendar[60], "PERFORMANCE"))
            self.assertEqual(reference.read(root / "checkpoint-20.json"), initial)
            account = final["accounts"]["C03"]
            self.assertEqual((D(account["net_pnl_cny"]), D(account["fees_cny"]), account["fills"], account["rejections"]),
                             (D(60), D(5), 1, 1))
            self.assertAlmostEqual(float(account["max_drawdown"]), 1 - 27000 / 30001)
            self.assertEqual(account["risk_stopped_sessions"], 59)
            self.assertEqual(account["mark_only_without_target"], [calendar[3]])
            self.assertEqual(final["cash_reference"]["nav_cny"], "30000")
            self.assertGreater(D(final["broad_60_reference"]["fees_cny"]), 0)


if __name__ == "__main__":
    unittest.main()
