"""Audit the November formal/shared-close bridge without computing economic outcomes."""

from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


MOUNT = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data"))
FORMAL = MOUNT / 'qtrade-unified-daily/versions/2026-11-20'
FORMAL_MANIFEST = '3d93a9ea0e76e1b7a9236d0058f45962fe194e4b9feaf86cadbff44ac95325ce'
FORMAL_ACCEPTANCE = '34581e20950761a19aa31fbd907c35377d8e3c734955115ecb8aad1562af9958'
SNAPSHOTS = MOUNT / 'personal-30k-p3-20261115-v1/daily/snapshots'
START, ASOF = '2026-11-02', '2026-12-07'
RAW_FIELDS = ['open', 'high', 'low', 'close', 'preclose', 'volume', 'amount']
HFQ_FIELDS = ['hfq_open', 'hfq_high', 'hfq_low', 'hfq_close']
FLAGS = ['raw_valid', 'adjustment_valid', 'candidate', 'score_eligible', 'buy_eligible', 'sell_eligible']
FIELDS = ['date', *FLAGS, *RAW_FIELDS, *HFQ_FIELDS, 'limit_up', 'limit_down']


def check(condition, why):
    if not condition:
        raise ValueError(why)


def read_pinned(path, expected, length=None):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == expected, f'Input SHA-256 mismatch: {path}')
    check(length is None or length == len(data), f'Input size mismatch: {path}')
    return data


def read_frame(root, relative, files, dates, columns):
    pin = files[relative]
    data = read_pinned(root / relative, pin['sha256'], pin['bytes'])
    frame = pq.read_table(io.BytesIO(data), columns=columns, filters=[('date', 'in', dates)]).to_pandas()
    check(frame['date'].tolist() == dates, f'Source session mismatch: {relative}')
    return frame.set_index('date')


def full_valid(frame, field, row_fields):
    values = frame[row_fields].to_numpy(dtype=float)
    return frame[field].eq(True) & np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)


def add_metadata(frame, counters):
    raw = full_valid(frame, 'raw_valid', RAW_FIELDS)
    hfq = full_valid(frame, 'adjustment_valid', HFQ_FIELDS)
    for day in frame.index:
        row = frame.loc[day]
        counts = counters[day]
        counts['rows'] += 1
        counts['raw_with_all_positive_fields'] += bool(raw.loc[day])
        counts['hfq_with_all_positive_fields'] += bool(hfq.loc[day])
        for name in FLAGS:
            counts[name] += bool(pd.notna(row[name]) and row[name])
        counts['finite_positive_limits'] += bool(pd.notna(row['limit_up']) and row['limit_up'] > 0 and
                                                 pd.notna(row['limit_down']) and row['limit_down'] > 0)


def add_overlap(a, b, counters):
    for name in FLAGS:
        mismatch = a[name].eq(True).ne(b[name].eq(True))
        for day in mismatch.index:
            counters[day][f'{name}_flag_mismatches'] += bool(mismatch.loc[day])
    for name, flag, basis, absolute, relative in [('raw', 'raw_valid', RAW_FIELDS, 0.00001, 0.0),
                                                 ('hfq', 'adjustment_valid', HFQ_FIELDS, 0.001, 0.0002)]:
        common = full_valid(a, flag, basis) & full_valid(b, flag, basis)
        match = np.isclose(a[basis].to_numpy(dtype=float), b[basis].to_numpy(dtype=float),
                           rtol=relative, atol=absolute).all(axis=1)
        for day, valid, equal in zip(a.index, common, match):
            counters[day][f'{name}_jointly_valid'] += bool(valid)
            counters[day][f'{name}_value_mismatches'] += bool(valid and not equal)


def main():
    formal = json.loads(read_pinned(FORMAL / 'manifest.json', FORMAL_MANIFEST))
    acceptance = json.loads(read_pinned(FORMAL / 'quality-acceptance.json', FORMAL_ACCEPTANCE))
    check(acceptance['state'] == 'PASSED' and acceptance['manifest_sha256'] == FORMAL_MANIFEST,
          'Formal advancement receipt mismatch')
    contract = json.loads(read_pinned(FORMAL / 'contract.json', formal['contract_sha256']))
    recent = sorted((SNAPSHOTS / ASOF).glob('*/bundle.json'))
    check(len(recent) == 1, 'Expected one accepted endpoint bundle')
    shared_root = recent[0].parent
    bundle = json.loads(recent[0].read_bytes())
    shared = json.loads(read_pinned(shared_root / 'manifest.json', bundle['manifest_pin']))
    check(shared['observed_at'] == bundle['observed_at'] and shared['sessions'][-1] == ASOF
          and shared['live_trading_enabled'] is False, 'Shared version clock or live setting mismatch')
    formal_dates = [day for day in contract['sessions'] if START <= day]
    overlap = [day for day in shared['sessions'] if day in formal_dates]
    shared_dates = [day for day in shared['sessions'] if day > formal_dates[-1]]
    check(overlap and shared_dates and len(shared['daily_files']) == 2759, 'Shared history coverage mismatch')
    formal_counts, tail_counts, comparison = (defaultdict(Counter) for _ in range(3))
    for symbol, path in sorted(shared['daily_files'].items()):
        formal_code = symbol[:2].lower() + '.' + symbol[2:]
        old = read_frame(FORMAL, 'daily/' + formal_code + '.parquet', formal['files'], formal_dates, FIELDS)
        new = read_frame(shared_root, path, shared['files'], [*overlap, *shared_dates], FIELDS)
        add_metadata(old, formal_counts)
        add_metadata(new.loc[shared_dates], tail_counts)
        add_overlap(old.loc[overlap], new.loc[overlap], comparison)
    result = {
        'formal_manifest_sha256': FORMAL_MANIFEST, 'formal_acceptance_sha256': FORMAL_ACCEPTANCE,
        'shared_manifest_path': str(shared_root / 'manifest.json'), 'shared_manifest_sha256': bundle['manifest_pin'],
        'shared_observed_at': bundle['observed_at'], 'instruments': len(shared['daily_files']),
        'formal_session_counts': dict(formal_counts), 'shared_tail_session_counts': dict(tail_counts),
        'overlap_comparison': dict(comparison),
        'combined_sessions': [*formal_dates, *shared_dates],
        'h3_clock_mature_upper_bound': len(formal_dates) + len(shared_dates) - 4,
        'h5_clock_mature_upper_bound': len(formal_dates) + len(shared_dates) - 6,
        'historical_pit_certified': False,
        'outcomes_or_factor_scores_computed': False,
        'live_trading_enabled': False,
    }
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
