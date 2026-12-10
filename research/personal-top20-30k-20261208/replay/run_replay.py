"""Run isolated native-paper and continuous-share comparisons on frozen candidate ranks."""

from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import asdict
from datetime import date
from decimal import Decimal as D
import json
import os
from pathlib import Path

import pandas as pd

from qtrade.domain import RuntimeMode
from qtrade.research.forward_paper import ForwardMarkOnlyTarget, ForwardPaperBook, ForwardTopkTarget
from qtrade.research.topk_forward import TopkPolicy, native_runtime

from four_seat import FourSeatBook, FractionalOrders, LIMITATIONS, P4_FEES, TOP20_FEES, freeze_review, outcome
from history import HistoricQuotes, file_hash, stamp

CLUSTER = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data"))
PROJECT = CLUSTER / 'personal-top20-30k-20261208' / 'replay'
FORMAL = CLUSTER / 'qtrade-unified-daily' / 'versions' / '2026-11-20'
PAPER = (CLUSTER / 'trusted-alpha-research-20261104' / 'p08-top20-paper-preopen-20261123-v1' / 'account')
SNAPSHOTS = CLUSTER / 'personal-30k-p3-20261115-v1' / 'daily' / 'snapshots'
NAMED_CASES = ('native-4', 'continuous-4', 'original-1m')


def as_json(value):
    return json.dumps(value, default=str, allow_nan=False, sort_keys=True, separators=(',', ':'))


def write_json(path, value):
    with path.open('x', encoding='utf-8') as output:
        output.write(as_json(value) + '\n')


def write_csv(path, columns, records):
    with path.open('x', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)


def score_groups(path):
    frame = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path, dtype={'signal_date': str})
    expected = {'signal_date', 'symbol', 'rank', 'score'}
    if not expected <= set(frame):
        raise ValueError('Scores require signal_date, symbol, rank and score')
    frame['signal_date'] = frame['signal_date'].map(lambda value: date.fromisoformat(str(value)[:10]).isoformat())
    frame['symbol'] = frame['symbol'].str.replace('.', '', regex=False).str.upper()
    if not frame['symbol'].str.fullmatch('(?:SH|SZ)[0-9]{6}').all():
        raise ValueError('Scores require canonical mainland A-share symbols')
    grouped = {}
    for day, group in frame.groupby('signal_date', sort=True):
        rows = group.sort_values('rank')
        if rows['rank'].tolist() != list(range(1, len(rows) + 1)) or rows['symbol'].duplicated().any():
            raise ValueError(f'Incomplete or duplicate ranking for {day}')
        ranked = tuple((row.symbol, D(str(row.score))) for row in rows.itertuples(index=False))
        if any(not score.is_finite() for _, score in ranked):
            raise ValueError(f'Non-finite score in {day}')
        if any(left[1] < right[1] for left, right in zip(ranked, ranked[1:])):
            raise ValueError(f'Score order and rank conflict in {day}')
        grouped[day] = {
            'ranks': ranked,
            'model_ids': sorted(map(str, rows['model_id'].unique())) if 'model_id' in rows else [],
            'sources': sorted(map(str, rows['score_source'].unique())) if 'score_source' in rows else [],
        }
    return grouped


def baseline_target(book, signal, day, scores, source_pin, runtime):
    generated, execution = stamp(signal, 18), stamp(day, 9, 30)
    common = (book.strategy_id, signal, source_pin, 'native-top20-unchanged', generated, execution, {}, LIMITATIONS)
    return (ForwardTopkTarget(*common, scores, date.fromisoformat(signal), TopkPolicy(20, 2, 5, D('.8')), runtime)
            if scores else ForwardMarkOnlyTarget(*common))


def normalized_day(result, market, *, scheduled, score_day, sequence):
    fills = result['fills']
    nav = result['net_asset_value']
    holdings = result['holdings']
    nav = D(nav) if nav is not None else None
    exposure = (sum((D(q) * market.securities[symbol].raw_close for symbol, q in holdings.items()), D(0)) / nav
                if nav is not None else None)
    max_weight = (max((D(q) * market.securities[symbol].raw_close / nav for symbol, q in holdings.items()), default=D(0))
                  if nav is not None else None)
    return {
        'session': result['session'], 'nav_cny': nav, 'cash_cny': result['cash'],
        'stock_exposure_fraction': exposure, 'maximum_single_weight': max_weight,
        'holding_count': len(holdings), 'review_scheduled': int(scheduled), 'review_eligible': int(bool(score_day)),
        'session_status': result['status'], 'signal_date': market.previous_session.isoformat(),
        'evaluation_block': sequence, 'fees_cny': sum((D(value['fee']) for value in fills), D(0)),
        'slippage_cny': sum((D(value.get('slippage_cny', 0)) for value in fills), D(0)),
        'bought_count': sum(order['side'] == 'BUY' for order in fills),
        'sold_count': sum(order['side'] == 'SELL' for order in fills),
        'replacements': result.get('replacements'), 'risk_stop': result.get('stops_new_risk', False),
        'traded_value_cny': sum((D(value['price']) * D(value['quantity']) for value in fills), D(0)),
    }


def write_case(case, output, quotes, execution_days, rankings, score_pin, cadence, target_exposure):
    destination = output / case
    destination.mkdir()
    opening_cash = D(1_000_000 if case == 'original-1m' else 30_000)
    account_options = {'strategy_id': 'research-top20-' + case, 'mode': RuntimeMode.PAPER,
                       'opening_cash': opening_cash, 'fees': TOP20_FEES if case == 'original-1m' else P4_FEES}
    if case == 'continuous-4':
        account, runtime = FractionalOrders(opening_cash), None
    elif case == 'native-4':
        account, runtime = FourSeatBook(destination / 'ledger', **account_options), None
    else:
        account, runtime = ForwardPaperBook(destination / 'ledger', **account_options), native_runtime()
    if case != 'continuous-4':
        account.recover(actor='isolated-authorized-historical-research')
    daily, previous, halted = [], None, None
    rejections, fill_ranks, missing_reviews = Counter(), Counter(), []
    fills_export = []
    with (destination / 'events.jsonl').open('x', encoding='utf-8') as events:
        for index, day in enumerate(execution_days):
            signal = quotes.calendar[quotes.offsets[day] - 1]
            scheduled = index % cadence == 0
            score_day = rankings.get(signal) if scheduled else None
            if scheduled and score_day is None:
                missing_reviews.append(signal)
            scores = score_day['ranks'] if score_day else ()
            if case == 'original-1m' and scores and len(scores) <= 20:
                raise ValueError('The native million-CNY baseline requires the complete ranked universe')
            symbols = set(previous['holdings'] if previous else {}) | {symbol for symbol, _ in scores}
            if case == 'original-1m':
                target = baseline_target(account, signal, day, scores, score_pin, runtime)
            else:
                prior_marks = quotes.signal_marks(signal, (symbol for symbol, _ in scores[:20]))
                target = freeze_review(account, date.fromisoformat(signal), stamp(day, 9, 30),
                                       scores, prior_marks, previous, review_scheduled=scheduled,
                                       source_pin=score_pin, fractional=case == 'continuous-4',
                                       target_exposure=target_exposure)
                symbols = set(previous['holdings'] if previous else {}) | {row.symbol for row in target.candidates}
            if case != 'continuous-4':
                account.freeze(target, now=target.generated_at)
            market = quotes.market(day, symbols)
            if case == 'continuous-4':
                result = outcome(target, market, account, previous)
            else:
                result = account.observe(target, market, now=market.observed_at)
            ranks = {symbol: rank for rank, (symbol, _) in enumerate(scores, 1)}
            for value in result['fills']:
                rank = value.get('candidate_rank', ranks.get(value['symbol']))
                if value['side'] == 'BUY':
                    fill_ranks[str(rank)] += 1
                fills_export.append(dict(value, session=day, signal_date=signal, candidate_rank=rank))
            rejections.update(result['blocked'].values())
            rejections.update(order['reason'] for order in result['orders'] if order.get('reason'))
            record = normalized_day(result, market, scheduled=scheduled, score_day=score_day,
                                    sequence=index // cadence + 1)
            diagnostics = {}
            if result['status'].startswith('HALTED'):
                diagnostics = {symbol: {'previous': quotes.row(signal, symbol), 'execution': quotes.row(day, symbol)}
                               for symbol in result['holdings'] if symbol in result['blocked']}
                # Pandas uses NaN for unavailable numerical fields.
                diagnostics = {symbol: {key: str(row) for key, row in values.items()}
                               for symbol, values in diagnostics.items()}
                halted = {'day': day, 'status': result['status'], 'blocked': result['blocked'],
                          'held_quote_diagnostics': diagnostics}
            events.write(as_json({'target': asdict(target), 'result': result, 'summary': record,
                                  'models': score_day['model_ids'] if score_day else [],
                                  'score_sources': score_day['sources'] if score_day else [],
                                  'halted_held_quotes': diagnostics}) + '\n')
            if halted:
                break
            daily.append(record)
            previous = result
    daily_columns = list(daily[0]) if daily else ['session', 'nav_cny', 'stock_exposure_fraction', 'review_eligible']
    write_csv(destination / 'daily.csv', daily_columns, daily)
    write_csv(destination / 'fills.csv', ['session', 'signal_date', 'symbol', 'side', 'candidate_rank',
                                         'quantity', 'price', 'raw_open', 'fee', 'slippage_cny',
                                         'internal_order_id'], fills_export)
    summary = {
        'case': case, 'opening_cash_cny': opening_cash, 'fees': asdict(account.fees),
        'planned_sessions': len(execution_days), 'completed_sessions': len(daily), 'halted': halted,
        'last_complete': daily[-1]['session'] if daily else None,
        'first_session': daily[0]['session'] if daily else None,
        'last_verified_nav_cny': daily[-1]['nav_cny'] if daily else None,
        'first_drawdown_stop': next((item['session'] for item in daily if item['risk_stop']), None),
        'missed_review_signal_days': missing_reviews, 'ranked_buy_fills': dict(fill_ranks),
        'rejection_events': dict(rejections), 'native_runtime': runtime,
    }
    write_json(destination / 'summary.json', summary)
    print(as_json(summary), flush=True)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--scores', required=True, type=Path)
    parser.add_argument('--start', required=True, help='First execution session; scored the previous close')
    parser.add_argument('--end', required=True, help='Last execution session')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--case', choices=NAMED_CASES, action='append')
    parser.add_argument('--formal', type=Path, default=FORMAL)
    parser.add_argument('--paper', type=Path, default=PAPER)
    parser.add_argument('--snapshots', type=Path, default=SNAPSHOTS)
    args = parser.parse_args()
    if os.environ.get('LIVE_TRADING_ENABLED') != 'false':
        raise ValueError('LIVE_TRADING_ENABLED=false is required')
    if not args.output.resolve().is_relative_to(PROJECT.resolve()):
        raise ValueError('Output must stay within the dedicated historical replay directory')
    quote_source = HistoricQuotes(args.formal, args.paper, args.snapshots)
    index = quote_source.offsets
    days = quote_source.calendar[index[args.start]:index[args.end] + 1]
    if not days:
        raise ValueError('Empty execution window')
    ranks = score_groups(args.scores)
    pin = file_hash(args.scores)
    if quote_source.calendar[index[days[0]] - 1] not in ranks:
        raise ValueError('First execution session requires the immediately preceding frozen signal')
    args.output.mkdir()
    etf = [quote_source.etf(day) for day in days]
    write_csv(args.output / 'etf.csv', list(etf[0]), etf)
    results = [write_case(case, args.output, quote_source, days, ranks, pin, 5, D('.80'))
               for case in args.case or NAMED_CASES]
    write_json(args.output / 'run.json', {
        'start': args.start, 'end': args.end, 'scores': str(args.scores), 'score_sha256': pin,
        'same_axis_end': min((case['last_complete'] or '' for case in results), default=None),
        'sources': quote_source.sources, 'market_formal_sha256': quote_source.formal_pin,
        'results': results, 'PAPER_ONLY': True, 'broker_orders_enabled': False,
    })


if __name__ == '__main__':
    main()
