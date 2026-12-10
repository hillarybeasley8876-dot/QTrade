"""Export pinned trade controls and corporate-action proxy inputs without calculating returns."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from audit_tail import MOUNT, check, read_frame, read_pinned


PREPARATION = MOUNT / 'personal-30k-regulatory-diagnostic-actual-20261110-v1/runtime/market-prep'
PREPARATION_SHA = '2756ed6970571c14271ca4821c63a24b7fb68ae05bfabf16f1f0788e74b6225e'
START, END = '2025-01-02', '2026-10-29'
COLUMNS = ['date', 'list_state', 'tradestatus', 'is_st', 'raw_valid', 'adjustment_valid', 'candidate',
           'open', 'high', 'low', 'close', 'limit_up', 'limit_down', 'buy_eligible', 'sell_eligible',
           'volume', 'amount', 'factor']


def controls(frame):
    listed = frame['list_state'].eq('LISTED')
    traded_values = frame[['open', 'high', 'low', 'close', 'volume', 'amount']].to_numpy(dtype=float)
    liquid = (traded_values > 0).all(axis=1) & np.isfinite(traded_values).all(axis=1)
    quoted = listed & frame['tradestatus'].eq('1') & liquid & frame['raw_valid'].eq(True)
    quoted &= frame['candidate'].eq(True)
    quoted &= frame['low'].le(np.minimum(frame['open'], frame['close']))
    quoted &= frame['high'].ge(np.maximum(frame['open'], frame['close']))
    buy_block = ~(quoted & frame['buy_eligible'].eq(True))
    sell_block = ~(quoted & frame['sell_eligible'].eq(True))
    capacity = np.where(quoted & quoted.shift(1, fill_value=False), frame['volume'].shift(1) * .01, 0.0)
    return frame.drop(columns=['high', 'low', 'volume', 'amount', 'buy_eligible', 'sell_eligible']).assign(
        buy_block=buy_block.astype(float), sell_block=sell_block.astype(float),
        capacity=capacity.astype('float32').astype(float))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    prepared = json.loads(read_pinned(PREPARATION / 'market-preparation.json', PREPARATION_SHA))
    calendar = prepared['calendar']
    past_start = calendar[calendar.index(START) - 1]
    dates = [day for day in calendar if past_start <= day <= END]
    source_root = Path(prepared['source_root'])
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    path = output / 'controls.parquet'
    writer = None
    row_count = 0
    try:
        for symbol in sorted(prepared['mainboard_instruments']):
            code = symbol[:2].lower() + '.' + symbol[2:]
            source = read_frame(source_root, f'daily/{code}.parquet', prepared['source_original_pins'], dates, COLUMNS)
            frame = controls(source).loc[START:END].reset_index()
            frame['instrument'] = symbol
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema, compression='zstd')
            writer.write_table(table.cast(writer.schema))
            row_count += table.num_rows
    finally:
        if writer is not None:
            writer.close()
    check(row_count == (len(dates) - 1) * len(prepared['mainboard_instruments']), 'Projected row count mismatch')
    with path.open('rb') as stream:
        output_sha = file_digest(stream, 'sha256').hexdigest()
    receipt = {'source_root': str(source_root), 'market_preparation_sha256': PREPARATION_SHA,
               'control_range': [START, END], 'control_rows': row_count, 'controls_sha256': output_sha,
               'outcomes_or_scores_computed': False, 'live_trading_enabled': False}
    (output / 'controls-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
