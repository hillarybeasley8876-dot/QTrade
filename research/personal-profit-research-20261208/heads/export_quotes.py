"""Stream a read-only price projection from the frozen remote preparation to stdout."""

import hashlib
import io
import json
import os
from pathlib import Path
import sys

import pandas as pd
import pyarrow.parquet as pq


MOUNT = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data"))
PREPARATION = MOUNT / 'personal-30k-regulatory-diagnostic-actual-20261110-v1/runtime/market-prep'
PREPARATION_SHA = '2756ed6970571c14271ca4821c63a24b7fb68ae05bfabf16f1f0788e74b6225e'
START, END = '2024-11-29', '2026-11-02'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned_read(path, pin):
    payload = path.read_bytes()
    require(len(payload) == pin['bytes'], f'Length mismatch: {path}')
    require(hashlib.sha256(payload).hexdigest() == pin['sha256'], f'SHA mismatch: {path}')
    return io.BytesIO(payload)


def main():
    payload = (PREPARATION / 'market-preparation.json').read_bytes()
    require(hashlib.sha256(payload).hexdigest() == PREPARATION_SHA, 'Wrong preparation')
    preparation = json.loads(payload)
    source_root = Path(preparation['source_root'])
    calendar = preparation['calendar']
    expected = [date for date in calendar if START <= date <= END]
    pieces = []
    for code in preparation['mainboard_instruments']:
        source_key = f'daily/{code[:2].lower()}.{code[2:]}.parquet'
        quote_key = f'raw-quotes/{code}.parquet'
        source = pinned_read(source_root / source_key, preparation['source_original_pins'][source_key])
        prepared = pinned_read(PREPARATION / quote_key, preparation['files'][quote_key])
        source_fields = ['date', 'open', 'close', 'amount', 'factor', 'hfq_open', 'hfq_close',
                         'raw_valid', 'adjustment_valid', 'tradestatus']
        prices = pq.read_table(source, columns=source_fields).to_pandas()
        prices = prices.loc[prices['date'].between(START, END)].reset_index(drop=True).copy()
        require(prices['date'].tolist() == expected, f'Original calendar mismatch: {code}')
        controls = pq.read_table(prepared, columns=['datetime', '$buy_block', '$sell_block', '$capacity']).to_pandas()
        dates = controls.index.strftime('%Y-%m-%d').tolist()
        require(dates == calendar, f'Prepared calendar mismatch: {code}')
        controls = controls.loc[START:END]
        require(controls.index.strftime('%Y-%m-%d').tolist() == expected,
                f'Projected control calendar mismatch: {code}')
        controls = controls.reset_index(drop=True)
        prices['instrument'] = code
        for field in ('buy_block', 'sell_block', 'capacity'):
            prices[field] = controls[f'${field}']
        pieces.append(prices)
    projection = pd.concat(pieces, ignore_index=True).to_parquet(
        index=False, compression='zstd', row_group_size=200_000)
    sys.stdout.buffer.write(projection)
    sys.stdout.buffer.flush()


if __name__ == '__main__':
    main()
