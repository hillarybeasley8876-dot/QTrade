"""Read the approved frozen historical data and completed native ledger pins."""

from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
import os
from pathlib import Path

import pandas as pd


MOUNT = (Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data")))
SOURCE = MOUNT / 'qtrade-unified-daily/versions/2026-11-02'
PREP = MOUNT / 'personal-30k-regulatory-diagnostic-actual-20261110-v1/runtime/market-prep'
TEN = MOUNT / 'personal-30k-p3-recovery-20261116-v1/portfolio/final-ma60-v2/paths/ma60'
FIVE = MOUNT / 'personal-profit-research-20261208-v1/replay/path-cadence5-actions59'
SPECS = (('SH600075', '2025-06-18', '2025-06-19', '0.02'),
         ('SH600925', '2025-06-30', '2025-07-01', '0.122'))


def read(path, expected=None):
    data = path.read_bytes()
    observed = sha256(data).hexdigest()
    if expected is not None and observed != expected:
        raise ValueError((path, 'SOURCE_PIN'))
    return json.loads(data), observed


def market(manifest):
    evidence = {}
    for symbol, record, ex, gross in SPECS:
        vendor = symbol[:2].lower() + '.' + symbol[2:]
        path = SOURCE / 'daily' / (vendor + '.parquet')
        data = pd.read_parquet(path, columns=['date', 'raw_valid', 'adjustment_valid', 'close', 'preclose',
                                             'factor', 'tradestatus'])
        prior, today = data.loc[data.date.isin([record, ex])].to_dict('records')
        if (prior['date'] != record or today['date'] != ex or not all(
                r['raw_valid'] and r['adjustment_valid'] and r['tradestatus'] == '1' for r in (prior, today))):
            raise ValueError((symbol, 'RAW_INPUT_DATES_OR_STATUS'))
        reference = (Decimal(str(prior['close'])) - Decimal(gross)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
        if reference != Decimal(str(today['preclose'])):
            raise ValueError((symbol, 'EX_REFERENCE'))
        relative = f'raw-quotes/{symbol}.parquet'
        prepared = PREP / relative
        prepared_pin = sha256(prepared.read_bytes()).hexdigest()
        if prepared_pin != manifest['files'][relative]['sha256']:
            raise ValueError((symbol, 'PREPARED_LEAF_PIN'))
        evidence[symbol] = {'record': prior, 'ex': today, 'official_gross_per_share': gross,
                            'numeric_reference_price': str(reference), 'raw_leaf_path': str(path),
                            'raw_leaf_sha256': sha256(path.read_bytes()).hexdigest(),
                            'prepared_leaf_path': str(prepared), 'prepared_leaf_sha256': prepared_pin}
    return evidence


def ledger(root):
    receipt, receipt_pin = read(root / 'acceptance.json')
    policy = receipt['policies']['S1']
    if receipt['state'] != 'COMPLETED' or policy['summary']['completed_closes'] != 440:
        raise ValueError((root, 'COMPLETED_NATIVE_PATH_EXPECTED'))
    pins = policy['recorder']['artifact_sha256']
    positions, pos_pin = read(root / 'S1/positions.json', pins['positions.json'])
    decisions, dec_pin = read(root / 'S1/decisions.json', pins['decisions.json'])
    orders, ord_pin = read(root / 'S1/execution-orders.json', pins['execution-orders.json'])
    pdays = {row['session']: row['holdings'] for row in positions['positions']}
    ddays = {row['session']: row for row in decisions['decisions']}
    result = {}
    for symbol, record, ex, _ in SPECS:
        decision = ddays[ex]
        result[symbol] = {
            'record_close_raw_holding': pdays[record].get(symbol, 0),
            'ex_open_held': symbol in decision['held_names'],
            'ex_order_ids': [order for order in decision['orders'] if order.endswith(':' + symbol)],
            'ex_executions_or_rejections': [o['order_id'] for o in orders['orders']
                                            if o['session'] == ex and o['instrument'] == symbol],
            'ex_close_raw_holding': pdays[ex].get(symbol, 0),
        }
    return {'archive': str(root), 'acceptance_sha256': receipt_pin, 'positions_sha256': pos_pin,
            'decisions_sha256': dec_pin, 'orders_sha256': ord_pin, 'events': result}


if __name__ == '__main__':
    manifest, prep_pin = read(PREP / 'market-preparation.json',
                              '2756ed6970571c14271ca4821c63a24b7fb68ae05bfabf16f1f0788e74b6225e')
    if manifest['source_root'] != str(SOURCE):
        raise ValueError('ORIGINAL_RAW_VERSION')
    print(json.dumps({'market_preparation_sha256': prep_pin, 'market_source_revision': manifest['source_revision'],
                      'symbols': market(manifest), 'completed_paths': {'original-10d': ledger(TEN), 'same-spec-5d': ledger(FIVE)}},
                     indent=2, sort_keys=True))
