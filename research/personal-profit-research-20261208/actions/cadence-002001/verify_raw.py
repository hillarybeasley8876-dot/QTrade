"""Read only the frozen SZ002001 record-date and ex-date vendor bars."""

from decimal import Decimal, ROUND_HALF_UP
from hashlib import file_digest
import json
import os
from pathlib import Path

import pyarrow.parquet as pq


MOUNT = (Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data")))
PREP = MOUNT/'personal-30k-regulatory-diagnostic-actual-20261110-v1/runtime/market-prep/market-preparation.json'
PREP_SHA = '2756ed6970571c14271ca4821c63a24b7fb68ae05bfabf16f1f0788e74b6225e'


def sha(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


assert sha(PREP) == PREP_SHA
preparation = json.loads(PREP.read_bytes())
name = 'daily/sz.002001.parquet'
source = Path(preparation['source_root'])/name
pin = preparation['source_original_pins'][name]
assert source.stat().st_size == pin['bytes'] and sha(source) == pin['sha256']
data = pq.read_table(source, columns=['date', 'open', 'close', 'preclose', 'hfq_open', 'hfq_close',
                                      'factor', 'raw_valid', 'adjustment_valid'])
record, ex = [row for row in data.to_pylist() if row['date'] in ('2025-01-21', '2025-01-22')]
assert (record['date'], ex['date']) == ('2025-01-21', '2025-01-22')
assert all(row['raw_valid'] and row['adjustment_valid'] for row in (record, ex))
reference = (Decimal(str(record['close'])) - Decimal('0.20')).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
assert reference == Decimal(str(ex['preclose'])) == Decimal('21.86')
print(json.dumps({'source': str(source), 'pin': pin, 'bars': [record, ex],
                  'official_cash_per_share': '0.20', 'computed_ex_reference_cny': str(reference),
                  'matches_frozen_vendor_preclose': True}, indent=2))
