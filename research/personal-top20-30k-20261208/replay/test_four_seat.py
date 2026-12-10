from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zoneinfo import ZoneInfo

os.environ['LIVE_TRADING_ENABLED'] = 'false'

from qtrade.domain import RuntimeMode
from qtrade.research.forward_paper import ObservedSecurity, ObservedSession

from four_seat import FourSeatBook, P4_FEES, freeze_review


def stamp(day, hour):
    return datetime.combine(day, time(hour), ZoneInfo('Asia/Shanghai'))


class FourSeatTest(unittest.TestCase):
    def test_limit_down_sell_does_not_release_cash_or_seat_and_limit_up_rolls(self):
        capital = D('30000')
        initial = date(2026, 10, 9)
        symbols = tuple('SH60000' + str(i) for i in range(8))
        raw_close = dict.fromkeys(symbols, D('10'))
        with TemporaryDirectory() as temporary:
            account = FourSeatBook(Path(temporary), strategy_id='four-test', mode=RuntimeMode.PAPER,
                                   opening_cash=capital, fees=P4_FEES)
            account.recover(actor='isolated-test')
            outcomes = []
            for index in range(6):
                day = initial + timedelta(days=index)
                prior, following = day - timedelta(days=1), day + timedelta(days=1)
                ranked = symbols if index == 0 else (symbols[4], symbols[5], *symbols[:4], *symbols[6:])
                scores = tuple((symbol, D(100-rank)) for rank, symbol in enumerate(ranked))
                previous = outcomes[-1] if outcomes else None
                target = freeze_review(account, prior, stamp(day, 9), scores, raw_close, previous,
                                       review_scheduled=index in (0, 5), source_pin='test-source')
                account.freeze(target, now=target.generated_at)
                securities = {}
                for symbol in symbols:
                    opening = D('10')
                    if index == 5 and symbol == symbols[3]:
                        opening = D('9')
                    if index == 5 and symbol == symbols[4]:
                        opening = D('11')
                    securities[symbol] = ObservedSecurity(symbol, 'SSE', opening, opening, 1000000,
                        100, D('.01'), False, False, D('11'), D('9'), True, 'raw', 1000000)
                market = ObservedSession(day, prior, following, stamp(day, 9), stamp(day, 15),
                                         stamp(day, 17), 'cal', 'market', securities)
                outcomes.append(account.observe(target, market, now=market.observed_at))

            first, last = outcomes[0], outcomes[-1]
            self.assertEqual(len(first['holdings']), 4)
            self.assertTrue(all(q == 500 for q in first['holdings'].values()))
            self.assertEqual(last['replacements'], 1)
            self.assertIn(symbols[3], last['holdings'])
            self.assertEqual(len(last['holdings']), 4)
            self.assertIn(symbols[5], last['holdings'])
            self.assertEqual(last['blocked'][symbols[3]], 'LIMIT_DOWN_SELL_BLOCKED')
            self.assertEqual(last['blocked'][symbols[4]], 'LIMIT_UP_BUY_BLOCKED')
            self.assertEqual(last['fills'][-1]['candidate_rank'], 2)
            self.assertEqual(last['fills'][-1]['quantity'], 500)
            self.assertEqual(D(last['fills'][-1]['price']), D('10.005'))
            account.db.close()


if __name__ == '__main__':
    unittest.main()
