"""Read immutable P4 decisions and forward maturity from the research cluster."""

from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3

import pandas as pd


MOUNT = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data"))
ROOT = MOUNT / 'personal-30k-p4-20261116-v1'
PAPER = ROOT / 'paper'
HORIZONS = (5, 10, 20)
TOP_N = 20
TARGET_DECISION = '2026-12-01'
TOLERANCE = Decimal('0.0000001')
FEN = Decimal('0.01')


def pin(value):
    return sha256(value).hexdigest()


def object_pin(value):
    return pin(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                          allow_nan=False).encode())


def require(condition, context):
    if not condition:
        raise ValueError(context)


def decimal(value):
    return Decimal(str(value))


def equal(left, right, context):
    require(abs(decimal(left) - decimal(right)) < TOLERANCE, (left, right, context))


def read_sqlite():
    with closing(sqlite3.connect((PAPER / 'account.sqlite3').as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        state = json.loads(db.execute("SELECT body FROM state WHERE key='account'").fetchone()[0])
        documents = defaultdict(dict)
        for kind, key, body, digest in db.execute('SELECT kind,key,body,sha256 FROM documents ORDER BY kind,key'):
            value = json.loads(body)
            require(object_pin(value) == digest, (kind, key, 'SQLITE_DOCUMENT_DIGEST'))
            documents[kind][key] = (value, digest)
        return state, documents


def verified_native(receipt):
    result = {}
    out = PAPER / receipt['native_output_relative']
    for name, expected in receipt['native_file_pins'].items():
        raw = (out / name).read_bytes()
        require(pin(raw) == expected, (out, name, 'NATIVE_RECEIPT_DIGEST'))
        if name in ('decisions.json', 'checkpoint.json'):
            result[name] = json.loads(raw)
    return result


@lru_cache(maxsize=None)
def day_manifests(day, observed_at):
    matches = []
    for path in sorted((ROOT / 'daily/snapshots' / day).glob('*/manifest.json')):
        raw = path.read_bytes()
        manifest = json.loads(raw)
        if manifest['observed_at'] == observed_at and manifest['sessions'][-1] == day:
            matches.append((path, manifest, pin(raw)))
    require(matches, (day, observed_at, 'NO_SETTLEMENT_MARKET_SNAPSHOT'))
    require(len({m[1]['parent_source_manifest_sha256'] for m in matches}) == 1,
            (day, 'CONFLICTING_PARENT_MARKET_IDENTITY'))
    return matches


@lru_cache(maxsize=None)
def quote(day, observed_at, symbol):
    candidates = []
    for manifest_path, manifest, digest in day_manifests(day, observed_at):
        rel = manifest['daily_files'].get(symbol)
        if rel is None:
            continue
        raw = (manifest_path.parent / rel).read_bytes()
        entry = manifest['files'][rel]
        require(len(raw) == entry['bytes'] and pin(raw) == entry['sha256'], (day, symbol, 'MARKET_LEAF_DIGEST'))
        candidates.append((raw, entry['sha256'], digest))
    if not candidates:
        return None
    columns = ['date', 'candidate', 'raw_valid', 'adjustment_valid', 'open', 'close', 'hfq_open',
               'source_observed_at', 'buy_eligible', 'sell_eligible']
    rows = []
    for raw, leaf_pin, manifest_pin in {r[1]: r for r in candidates}.values():
        data = pd.read_parquet(BytesIO(raw), columns=columns)
        row, = data.loc[data['date'] == day].to_dict('records')
        rows.append({key: (None if pd.isna(value) else value) for key, value in row.items()})
    require(all(row == rows[0] for row in rows), (day, symbol, 'CONFLICTING_SETTLEMENT_MARKET_VALUES'))
    return {**rows[0], 'leaf_sha256s': sorted({r[1] for r in candidates}),
            'manifest_sha256s': sorted({r[2] for r in candidates})}


def benchmark_quotes(docs, settled):
    result = {}
    intents_by_signal = defaultdict(list)
    for intent, _ in docs['intent'].values():
        intents_by_signal[intent['signal_session']].append(intent)
    for day in settled:
        by_day = intents_by_signal[day]
        if len(by_day) != 1:
            continue
        intent, = by_day
        market = intent['market_filter_observation']
        paths = [(Path(path), digest) for path, digest in market['used_inputs'].items()
                 if Path(path).name == 'sh.510300.json' and Path(path).parent.name == day]
        if len(paths) != 1:
            continue
        path, digest = paths[0]
        original = path.read_bytes()
        require(pin(original) == digest, (day, 'ETF_FROZEN_COLLECTION_PIN'))
        captured = json.loads(original)
        collected_at = datetime.fromisoformat(captured['observed_at'])
        require(captured['instrument'] == 'sh.510300' and captured['session'] == day and
                captured['state'] == 'OBSERVED' and market['signal_session'] == day and
                datetime.fromisoformat(f'{day}T15:00:00+08:00') <= collected_at <=
                datetime.fromisoformat(market['available_at']) <= datetime.fromisoformat(intent['data_ready_at']) <=
                datetime.fromisoformat(intent['signal_generated_at']) <= datetime.fromisoformat(intent['frozen_at']) <
                datetime.fromisoformat(f"{intent['execution_session']}T09:30:00+08:00"), (day, 'ETF_COLLECTION_CLOCK'))
        observed = {}
        for kind, adjustment in (('raw', '3'), ('hfq', '1')):
            source = captured['observations'][kind]
            row, = source['rows']
            schema = source['schema_version']
            require(source['request']['adjustflag'] == row['adjustflag'] == adjustment and
                    source['request']['code'] == row['code'] == 'sh.510300' and row['date'] == day and
                    row['tradestatus'] == '1' and source['body_complete'] and
                    decimal(row['open']) > 0 and decimal(row['close']) > 0 and
                    decimal(row['low']) <= min(decimal(row['open']), decimal(row['close'])) <=
                    max(decimal(row['open']), decimal(row['close'])) <= decimal(row['high']) and
                    datetime.fromisoformat(source['observed_at']) <= collected_at and
                    schema in {'qtrade.dynamic-pool-source.v1', 'qtrade.personal-alternate-daily-observation.v1'},
                    (day, kind, 'ETF_BAR_EVIDENCE'))
            observed[kind] = row
        require(market['closes'][-1]['session'] == day and
                decimal(market['closes'][-1]['close']) == decimal(observed['raw']['close']),
                (day, 'ETF_FROZEN_RAW_CLOSE'))
        source = captured['observations']['hfq']
        if source['schema_version'] == 'qtrade.personal-alternate-daily-observation.v1':
            require(source['source_basis'] == 'ETF_FACTOR_CONTINUITY_FROM_BAOSTOCK_HFQ' and
                    source['input_manifest_sha256'] == captured['observations']['raw']['input_manifest_sha256'],
                    (day, 'ETF_ALTERNATE_FACTOR_BASIS'))
        result[day] = {'hfq_open': observed['hfq']['open'], 'raw_close': observed['raw']['close'],
                       'collection_sha256': digest, 'collection_schema': source['schema_version'],
                       'capture_basis': source.get('source_basis'), 'collection_at': captured['observed_at'],
                       'following_intent_id': intent['intent_id'], 'following_intent_data_pin': intent['data_pin']}
    return result


def fees(order, band):
    notional = decimal(order['price']) * order['raw_shares']
    commission = max(notional * decimal(band['commission_rate']), decimal(band['minimum_commission_cny']))
    regulatory = (Decimal(0) if band['commission_includes_regulatory_fees'] else
                  notional * decimal(band['additional_regulatory_rate']))
    stamp = notional * decimal(band['sell_stamp_rate']) * (order['direction'] == 0)
    transfer = notional * decimal(band['transfer_rate'])
    pieces = {k: v.quantize(FEN, rounding=ROUND_HALF_UP) for k, v in (
        ('commission', commission), ('regulatory', regulatory), ('stamp', stamp), ('transfer', transfer))}
    for key, amount in pieces.items():
        equal(order['fee_components'][key], amount, (order['order_id'], key))
    return sum(pieces.values())


def audit():
    state, docs = read_sqlite()
    checkpoint = state['checkpoint']
    require(object_pin(checkpoint) == state['checkpoint_id'], 'LATEST_CHECKPOINT_DIGEST')
    settled = list(docs['settlement'])
    require(settled == state['completed_sessions'] and settled[0] == '2026-11-17', 'SETTLED_PREFIX')
    config, config_pin = docs['config']['account']
    require(config['live_trading_enabled'] is config['broker_orders_enabled'] is False, 'EXPECTED_PAPER')
    market_clocks = {day: value[0]['market_observed_at'] for day, value in docs['settlement'].items()}
    positions = {row['session']: row for row in checkpoint['positions']}
    decision_rows = {row['session']: row for row in checkpoint['decisions']}
    accounting = {row['session']: row for row in checkpoint['accounting']['daily']}
    require(list(positions) == list(decision_rows) == list(accounting) == settled, 'CHECKPOINT_PREFIX')
    orders = defaultdict(list)
    for order in checkpoint['orders']:
        orders[order['session']].append(order)

    cash = decimal(config['execution_contract']['initial_cash_cny'])
    initial = cash
    held = Counter()
    fills = 0
    fees_paid = Decimal(0)
    maximum_drawdown = Decimal(0)
    high = initial
    decisions = []
    target = None
    for index, day in enumerate(settled):
        receipt, receipt_pin = docs['settlement'][day]
        require(receipt['execution_sessions'] == settled[:index + 1] and all(
            docs['input'][d][0]['input_id'] == input_id for d, input_id in receipt['input_ids'].items()),
            (day, 'LEDGER_INPUT_PREFIX'))
        original_files = verified_native(receipt)
        original = original_files['decisions.json']['decisions'][-1]
        require(original['session'] == day and original == decision_rows[day], (day, 'ORIGINAL_DECISION'))
        if day == TARGET_DECISION:
            target = {'original_decision': original, 'original_decision_sha256': object_pin(original),
                      'native_length': len(original_files['decisions.json']['decisions']), 'native_orders': orders[day]}
        ledger = accounting[day]
        require(not ledger['bonus_share_credits'], (day, 'UNHANDLED_SHARE_CREDIT'))
        cash += decimal(ledger['cash_credit_cny']) + decimal(ledger['settlement_cash_credit_cny'])
        day_fees = Decimal(0)
        opening_holdings = held.copy()
        for order in orders[day]:
            if order['raw_shares'] == 0:
                require(order['rejection'], (day, 'ZERO_TRADE_WITHOUT_REJECTION'))
                continue
            symbol = order['instrument']
            shares = order['raw_shares']
            direction = 1 if order['direction'] == 1 else -1
            require(shares > 0 and shares % 100 == 0, (order['order_id'], 'LOT_SIZE'))
            if direction == -1:
                require(opening_holdings[symbol] >= shares, (order['order_id'], 'T_PLUS_ONE_RAW_HOLDINGS'))
                opening_holdings[symbol] -= shares
            prices = quote(day, market_clocks[day], symbol)
            require(prices and prices['raw_valid'], (day, symbol, 'RAW_FILL_QUOTE'))
            equal(order['raw_reference_open'], prices['open'], order['order_id'])
            price = decimal(prices['open']) * (1 + direction * decimal(order['slippage_bps_per_side']) / 10000)
            notional = price * shares
            equal(order['price'], price, order['order_id'])
            equal(order['trade_value'], notional, order['order_id'])
            band, = (band for band in config['execution_contract']['fees']['bands']
                     if band['effective_from'] <= day <= band['effective_until'])
            fee = fees(order, band)
            equal(order['fee'], fee, order['order_id'])
            cash -= direction * notional + fee
            held[symbol] += direction * shares
            day_fees += fee
            fills += 1
        active = {sym: qty for sym, qty in held.items() if qty > 0}
        position = positions[day]
        require(active == position['holdings'] and len(active) <= 3,
                (day, 'RAW_CLOSING_HOLDINGS'))
        stock = Decimal(0)
        for symbol, shares in active.items():
            prices = quote(day, market_clocks[day], symbol)
            require(prices and prices['raw_valid'], (day, symbol, 'RAW_MARK_QUOTE'))
            equal(position['close_prices'][symbol], prices['close'], (day, symbol))
            stock += decimal(prices['close']) * shares
        receivable = sum(decimal(ledger[k]) for k in (
            'dividend_receivable_cny', 'settlement_receivable_cny', 'bonus_receivable_value_cny'))
        nav = cash + stock + receivable
        for actual, expected, component in (
            (position['cash'], cash, 'cash'), (ledger['cash'], cash, 'cash_accounting'),
            (position['market_value'], stock, 'stock'), (ledger['stock_value'], stock, 'stock_accounting'),
            (position['net_asset_value'], nav, 'nav'), (ledger['nav'], nav, 'nav_accounting'),
            (ledger['fees'], day_fees, 'fees'),
        ):
            equal(actual, expected, (day, component))
        fees_paid += day_fees
        high = max(high, nav)
        maximum_drawdown = max(maximum_drawdown, (high - nav) / high)
        market = day_manifests(day, market_clocks[day])
        decisions.append({'session': day, 'settlement_sha256': receipt_pin,
                          'market_snapshot_parent_sha256': market[0][1]['parent_source_manifest_sha256'],
                          'market_snapshot_manifest_sha256s': sorted(p[2] for p in market),
                          'market_observed_at': market_clocks[day], 'input_id': docs['input'][day][0]['input_id'],
                          'native_decisions_sha256': receipt['native_file_pins']['decisions.json'],
                          'native_checkpoint_id': receipt.get('native_checkpoint_id'), 'checkpoint_id': receipt['checkpoint_id'],
                          'decision_row_sha256': object_pin(original), 'rebalance': original['rebalance'],
                          'prior_cash': original.get('prior_cash'), 'prior_nav': original.get('prior_nav'),
                          'orders': original['orders'], 'fills': sum(o['raw_shares'] > 0 for o in orders[day]),
                          'buy_risk_permitted': original['risk_accepts_new'], 'held_names_at_open': original['held_names'],
                          'held_names_at_close': active, 'fees_cny': str(day_fees), 'cash_cny': str(cash), 'nav_cny': str(nav)})
    require(decisions[-1]['checkpoint_id'] == state['checkpoint_id'], 'SETTLEMENT_CHECKPOINT_DIGEST')

    ranks = []
    known_sessions = sorted(set(docs['intent']) | set(settled))
    benchmark = benchmark_quotes(docs, settled)
    eligible_states = Counter()
    for day, (intent, intent_pin) in docs['intent'].items():
        require(intent['execution_session'] == day and intent['live_trading_enabled'] is False and
                datetime.fromisoformat(intent['frozen_at']) < datetime.fromisoformat(f'{day}T09:30:00+08:00'),
                (day, 'FROZEN_PREOPEN_INTENT'))
        rows = {row['instrument']: row for row in intent['predictions']}
        full_rank = sorted((r for r in rows.values() if r['score'] is not None),
                           key=lambda r: (-r['score'], r['instrument']))
        rank_order = {row['instrument']: i for i, row in enumerate(full_rank, 1)}
        codes = intent['ranked_eligible_instruments'][:TOP_N]
        small = []
        for rank, sym in enumerate(codes, 1):
            row = rows[sym]
            require(row['rank'] == rank and row['state'] == 'ELIGIBLE' and
                    row['session'] == intent['signal_session'], (day, sym, 'FROZEN_ELIGIBLE_RANK'))
            entry = quote(day, market_clocks[day], sym) if day in market_clocks else None
            reports = {}
            for horizon in HORIZONS:
                endpoint_index = known_sessions.index(day) + horizon
                if endpoint_index >= len(settled):
                    endpoint = known_sessions[endpoint_index] if endpoint_index < len(known_sessions) else None
                    reports[f'h{horizon}'] = {'state': 'NOT_MATURE_AT_CONFIRMED_CLOSE', 'endpoint': endpoint}
                    eligible_states[(horizon, 'NOT_MATURE_AT_CONFIRMED_CLOSE')] += 1
                    continue
                endpoint = settled[endpoint_index]
                exit_ = quote(endpoint, market_clocks[endpoint], sym)
                verified = all(q and q['candidate'] and q['raw_valid'] and q['adjustment_valid'] and
                               q['hfq_open'] is not None and q['hfq_open'] > 0 for q in (entry, exit_))
                gross = exit_['hfq_open'] / entry['hfq_open'] - 1 if verified else None
                etf = (float(decimal(benchmark[endpoint]['hfq_open']) / decimal(benchmark[day]['hfq_open']) - 1)
                       if day in benchmark and endpoint in benchmark else None)
                reports[f'h{horizon}'] = {
                    'state': 'OBSERVED_ADJUSTED_OPEN_WINDOW' if verified else 'ENDPOINT_SOURCE_UNKNOWN',
                    'endpoint': endpoint, 'entry': entry, 'exit': exit_,
                    'observed_at': max(market_clocks[day], market_clocks[endpoint]),
                    'gross_return': gross, 'etf_gross_return': etf,
                    'gross_excess': gross - etf if gross is not None and etf is not None else None,
                }
                eligible_states[(horizon, reports[f'h{horizon}']['state'])] += 1
            small.append({'eligible_rank': rank, 'all_scored_rank': rank_order[sym],
                          'instrument': sym, 'score': row['score'], 'prior_raw_close': row['raw_close'],
                          'source_observed_at': row['available_at'], 'gross_price_windows': reports})
        ranks.append({'execution_session': day, 'signal_session': intent['signal_session'],
                      'rebalance': decision_rows.get(day, {}).get('rebalance'), 'settled': day in market_clocks,
                      'intent_id': intent['intent_id'], 'intent_sha256': intent_pin,
                      'prior_checkpoint_id': intent['prior_checkpoint_id'], 'frozen_at': intent['frozen_at'],
                      'data_pin': intent['data_pin'], 'signal_pin': intent['signal_content_hash'],
                      'model': intent['model'], 'score_states': dict(Counter(r['state'] for r in rows.values())),
                      'eligible_count': len(intent['ranked_eligible_instruments']), 'top': small})
    require(target is not None, 'TARGET_DECISION_GAP')
    target['checkpoint_binding'] = next(d for d in decisions if d['session'] == TARGET_DECISION)
    target['raw_decision_exclusion_for_SZ002046'] = [r for r in target['original_decision']['exclusions']
                                                   if r.get('instrument') == 'SZ002046']
    target['frozen_top3'] = next(r for r in ranks if r['execution_session'] == TARGET_DECISION)['top'][:3]
    require(target['raw_decision_exclusion_for_SZ002046'] == [
        {'instrument': 'SZ002046', 'reason': 'HELD_OR_RESERVED_NAME_LIMIT'}], 'TARGET_EXCLUSION')
    return {'verified_at': datetime.now(timezone.utc).isoformat(), 'source_mode': 'SQLITE_MODE_RO_QUERY_ONLY',
            'account_config_sha256': config_pin, 'latest_checkpoint_id': state['checkpoint_id'],
            'confirmed_close': settled[-1], 'live_trading_enabled': False, 'broker_orders_enabled': False,
            'calendar': settled, 'initial_cny': str(initial), 'cash_cny': str(cash), 'nav_cny': str(nav),
            'net_cny': str(nav - initial), 'maximum_drawdown': str(maximum_drawdown), 'fills': fills,
            'fees_cny': str(fees_paid), 'settlements': decisions, 'intents_and_top_ranks': ranks,
            'benchmark_instrument': 'SH510300', 'benchmark_verified_open_rows': benchmark,
            'forward_stock_price_window_states': {f'h{horizon}:{state}': n
                                                  for (horizon, state), n in sorted(eligible_states.items())},
            'target_decision': target}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, ensure_ascii=False, allow_nan=False))
