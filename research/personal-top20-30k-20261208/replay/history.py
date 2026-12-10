"""Read-only frozen original-paper and formal historical prices for research replay."""

from datetime import date, datetime, time
from decimal import Decimal as D
from functools import lru_cache
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import pandas as pd

from qtrade.research.daily_top20_paper import observed_action_continuity
from qtrade.research.forward_paper import ObservedSecurity, ObservedSession

from four_seat import SHANGHAI

FORMAL_LAST = '2026-11-20'
STOCK_FIELDS = ('date', 'raw_valid', 'tradestatus', 'is_st', 'open', 'close', 'preclose',
                'volume', 'limit_up', 'limit_down', 'hfq_close', 'factor', 'limit_rule')


def file_hash(path):
    with Path(path).open('rb') as handle:
        return sha256(handle.read()).hexdigest()


def pinned_bytes(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Archived input SHA mismatch at {path}')
    return raw


def read(path):
    return json.loads(path.read_bytes())


def positive(value):
    return D(str(value)) if value is not None and math.isfinite(float(value)) and value > 0 else None


def stamp(day, h, m=0):
    return datetime.combine(date.fromisoformat(day), time(h, m), SHANGHAI)


class HistoricQuotes:
    def __init__(self, formal, paper, snapshots):
        self.formal, self.paper, self.snapshots = formal, paper, snapshots
        acceptance = read(formal / 'quality-acceptance.json')
        if (acceptance['last_session'] != FORMAL_LAST or not acceptance['formal_experiments_allowed']
                or acceptance['live_trading_enabled']):
            raise ValueError('Unexpected formal archive authorization or bounds')
        self.formal_pin = acceptance['manifest_sha256']
        self.formal_manifest = json.loads(pinned_bytes(formal / 'manifest.json', self.formal_pin))
        self.calendar_pin = self.formal_manifest['files']['calendar.json']['sha256']
        calendar = json.loads(pinned_bytes(formal / 'calendar.json', self.calendar_pin))
        formal_calendar = {row['calendar_date'] for row in calendar['rows'] if row['is_trading_day'] == '1'}
        paper_config = read(paper / 'config.json')
        if set(paper_config['calendar']).intersection(formal_calendar) != {
            s for s in paper_config['calendar'] if s <= FORMAL_LAST
        }:
            raise ValueError('Forward and formal calendars disagree')
        self.calendar = sorted(formal_calendar | set(paper_config['calendar']))
        self.offsets = {day: index for index, day in enumerate(self.calendar)}
        self.benchmark = {}
        self.sources = {}

    @lru_cache(maxsize=32)
    def daily_source(self, day):
        if day <= FORMAL_LAST:
            return self.formal, self.formal_manifest, self.formal_pin
        original = read(self.paper / 'sessions' / f'{day}.json')
        pin = original['market_evidence']
        for file in sorted((self.snapshots / day).glob('*/bundle.json')):
            bundle = read(file)
            if bundle['manifest_pin'] == pin:
                manifest = json.loads(pinned_bytes(file.parent / 'manifest.json', pin))
                if manifest['sessions'][-1] != day or manifest['live_trading_enabled']:
                    raise ValueError('Daily source belongs to another day or mode')
                return file.parent, manifest, pin
        raise ValueError(f'No archive matches {day} original ledger market SHA {pin}')

    @lru_cache(maxsize=500)
    def table(self, day, symbol):
        root, manifest, _ = self.daily_source(day)
        if day <= FORMAL_LAST:
            relative = f'daily/{symbol[:2].lower()}.{symbol[2:]}.parquet'
        else:
            relative = manifest['daily_files'].get(symbol)
        if relative not in manifest['files']:
            return {}
        data = pinned_bytes(root / relative, manifest['files'][relative]['sha256'])
        rows = pd.read_parquet(io.BytesIO(data), columns=list(STOCK_FIELDS))
        if rows['date'].duplicated().any():
            raise ValueError(f'Duplicate market dates for {symbol}')
        return {row['date']: row for row in rows.to_dict('records')}

    def row(self, day, symbol):
        source = FORMAL_LAST if day <= FORMAL_LAST else day
        return self.table(source, symbol).get(day)

    def signal_marks(self, signal, symbols):
        return {symbol: positive(row['close']) for symbol in symbols
                if (row := self.row(signal, symbol)) and row['raw_valid']}

    def security(self, day, previous, symbol, pin):
        current, prior = self.row(day, symbol), self.row(previous, symbol)
        if current is None or prior is None:
            return None
        if current['tradestatus'] not in ('0', '1') or current['is_st'] not in ('0', '1'):
            return None
        suspended = current['tradestatus'] == '0'
        reference = prior
        if not suspended and not prior['raw_valid'] and prior['tradestatus'] == '0':
            # One confirmed suspension carries the last known mark. Verify continuity
            # on resumption against that mark, but retain the actual one-day volume gate.
            prior_index = self.offsets[previous]
            reference = self.row(self.calendar[prior_index - 1], symbol) if prior_index else None
        action_clear = observed_action_continuity(reference, current) if reference else None
        opening, closing = positive(current['open']), positive(current['close'])
        previous_close = positive(prior['close'])
        if suspended and not current['raw_valid'] and prior['raw_valid'] and previous_close is not None:
            opening = closing = previous_close
            action_clear = True
        elif not current['raw_valid']:
            return None
        if opening is None or closing is None:
            return None
        # Preserve real status and price precision. HFQ is used solely to validate continuity.
        return ObservedSecurity(
            symbol, 'SSE' if symbol.startswith('SH') else 'SZSE', opening, closing,
            int(positive(current['volume']) or 0), 100, D('.01'), suspended, current['is_st'] == '1',
            positive(current['limit_up']), positive(current['limit_down']), action_clear, pin,
            int(positive(prior['volume']) or 0) if prior['raw_valid'] else None,
        )

    def market(self, day, symbols):
        index = self.offsets[day]
        previous, following = self.calendar[index - 1], self.calendar[index + 1]
        root, manifest, pin = self.daily_source(day)
        self.sources[day] = {'manifest_sha256': pin, 'archive': str(root),
                             'source_observed_at': manifest.get('observed_at', manifest.get('sealed_at'))}
        securities = {symbol: row for symbol in sorted(symbols)
                      if (row := self.security(day, previous, symbol, pin)) is not None}
        return ObservedSession(
            date.fromisoformat(day), date.fromisoformat(previous), date.fromisoformat(following),
            stamp(day, 9, 30), stamp(day, 15), stamp(day, 18), self.calendar_pin, pin, securities,
        )

    @lru_cache(maxsize=1)
    def formal_benchmark(self):
        relative = 'benchmark/sh.510300.parquet'
        pin = self.formal_manifest['files'][relative]['sha256']
        data = pinned_bytes(self.formal / relative, pin)
        frame = pd.read_parquet(io.BytesIO(data))
        return {row['date']: (row, pin) for row in frame.to_dict('records')}

    def etf(self, day):
        if day <= FORMAL_LAST:
            row, pin = self.formal_benchmark()[day]
            if not row['raw_valid'] or not row['adjustment_valid']:
                raise ValueError(f'Invalid historical ETF at {day}')
            opening, close = row['open'], row['close']
            hfq_open, hfq_close = row['hfq_open'], row['hfq_close']
        else:
            folder, _, _ = self.daily_source(day)
            original = read(self.paper / 'sessions' / f'{day}-benchmark.json')
            pin = original['source_sha256']
            observation = json.loads(pinned_bytes(folder / 'benchmark-observation.json', pin))
            raw, hfq = (next(row for row in observation['observations'][basis]['rows'] if row['date'] == day)
                        for basis in ('raw', 'hfq'))
            opening, close = raw['open'], raw['close']
            hfq_open, hfq_close = hfq['open'], hfq['close']
        values = dict(date=day, raw_open=opening, raw_close=close, hfq_open=hfq_open,
                      hfq_close=hfq_close, source_sha256=pin)
        if any(not math.isfinite(float(values[field])) or D(str(values[field])) <= 0
               for field in ('raw_open', 'raw_close', 'hfq_open', 'hfq_close')):
            raise ValueError(f'ETF OHLC is missing at {day}')
        return values
