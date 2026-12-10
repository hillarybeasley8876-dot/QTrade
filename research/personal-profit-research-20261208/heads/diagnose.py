"""Evaluate original frozen M4 score heads on the accepted trading calendar."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data"))
RECOVERY = BASE / 'personal-p3-20261116-recovery-v1'
NATIVE = RECOVERY / 'completed-research-thin-v1/final-ma60-v2/paths/ma60'
QUARTERLY = RECOVERY / 'quarterly-models-actual-v1/merged/M4/predictions.parquet'
INITIAL = RECOVERY / 'models-actual-v1/M4/predictions.parquet'
PREPARATION = BASE / 'personal-p2-20261114-v1/inputs/preparation/market-preparation.json'
ETF = BASE / 'personal-long-term-profit-20261121-v1/baseline-inputs/hu-shen-300-hfq-open.parquet'
MA60 = RECOVERY / 'ma60/SH510300-raw-close-v1.parquet'
SELECTION_EXCLUSIONS = {'REGULATORY_RISK_NEW_BUY', 'FINAL_CASH_CANCELLED_SECURITY',
                        'MAINBOARD_ASOF_PERMISSION', 'THEME_ASOF_UNKNOWN'}
PERIODS = (5, 10, 20)
GROUPS = {'top1': (1, 1), 'top3': (1, 3), 'top5': (1, 5), 'ranks4to10': (4, 10)}


def verify(path, expected=None):
    with path.open('rb') as stream:
        actual = file_digest(stream, 'sha256').hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f'Hash mismatch: {path}')
    return actual


def load_json(path):
    return json.loads(path.read_bytes())


def gross_ratio(end, begin):
    return (end.where(end.gt(0)) / begin.where(begin.gt(0))) - 1


def positive_price(price):
    return price.where(np.isfinite(price) & price.gt(0))


def frozen_inputs(root):
    paths = {
        PREPARATION: '2756ed6970571c14271ca4821c63a24b7fb68ae05bfabf16f1f0788e74b6225e',
        ETF: '96452fc881faf592af9d47b94f6afe0694b3242b9de1fd54f11bd234255a3db3',
        MA60: 'e13daa4c946e7d8cd9349878d048e4aaca238ee2c5e17d7dfec280c875559763',
        QUARTERLY: '2aeaab15c978718423b229d8d9c90cae537bfb4be6a9b9dde4373951a729ff67',
        INITIAL: '817a5616f0b00e8ddf277b278f4723d38e2b1bf5dc76e5dac0175e4831ea1b5f',
        NATIVE / 'request.json': '7dd4f728f84ee94b58ec9d772af64ce1c6f28982f08057ab494c02ccb2b28788',
        NATIVE / 'acceptance.json': '75ea3bd5e82d775e4bb5f35a95859bc611fb726ea96bb80a289af92e3807df69',
        NATIVE / 'S1/checkpoint.json': '95518647126345fab4046cf8bfeee0dc86c4c2052f3fcaa35fb57f4cfb336f3e',
        NATIVE / 'S1/contract.json': 'f074072944621b94eb83a28af76755562ba4bbf8083eb63bb3f34aa8e110b1a0',
    }
    pins = {str(path): verify(path, pin) for path, pin in paths.items()}
    preparation = load_json(PREPARATION)
    checkpoint = load_json(NATIVE / 'S1/checkpoint.json')
    for name in ('decisions.json', 'execution-orders.json'):
        path = NATIVE / 'S1' / name
        pins[str(path)] = verify(path, checkpoint['native_artifact_pins'][name])
    inputs = root / 'inputs'
    daily_path = inputs / 'daily-inputs.parquet'
    raw_path = inputs / 'frozen-quotes.parquet'
    pins[str(daily_path)] = verify(daily_path, preparation['files']['daily-inputs.parquet']['sha256'])
    pins[str(raw_path)] = verify(raw_path, 'af832af75fb5bfad4ef11ad61efd196a7179e1e1a5b15268bfaff0f10f9fa097')
    request = load_json(NATIVE / 'request.json')
    acceptance = load_json(NATIVE / 'acceptance.json')
    if request['prediction_sha256'] != acceptance['prediction_sha256'] or acceptance['state'] != 'COMPLETED':
        raise ValueError('Wrong original native acceptance')
    decisions = load_json(NATIVE / 'S1/decisions.json')['decisions']
    execution = request['execution_sessions']
    if execution != checkpoint['completed_sessions'] or execution != [d['session'] for d in decisions]:
        raise ValueError('Native dates do not agree')
    if [i for i, d in enumerate(decisions) if d['rebalance']] != list(range(0, 440, 10)):
        raise ValueError('Unexpected original rebalance clock')
    orders = load_json(NATIVE / 'S1/execution-orders.json')['orders']
    daily = pd.read_parquet(daily_path, filters=[('date', '>=', '2024-11-29')],
                            columns=['date', 'instrument', 'hfq_open', 'candidate', 'adjustment_valid'])
    raw = pd.read_parquet(raw_path).rename(columns={'hfq_open': 'original_hfq_open',
                                                   'adjustment_valid': 'original_adjustment_valid'})
    quotes = raw.merge(daily, on=['date', 'instrument'], validate='one_to_one', how='outer', indicator=True)
    if not quotes['_merge'].eq('both').all():
        raise ValueError('Frozen price keys do not agree')
    if not np.allclose(quotes['original_hfq_open'], quotes['hfq_open'], equal_nan=True, rtol=0, atol=0):
        raise ValueError('Frozen endpoint open disagrees with original')
    quotes['gross_open'] = positive_price(quotes['hfq_open']).where(quotes['candidate'] & quotes['adjustment_valid'])
    observed = quotes['raw_valid'] & quotes['original_adjustment_valid'] & quotes['tradestatus'].eq('1')
    quotes['observed'] = observed
    quotes['clean_close'] = positive_price(quotes['hfq_close']).where(observed)
    quotes['clean_amount'] = positive_price(quotes['amount']).where(observed)
    quotes = quotes.drop(columns=['_merge']).set_index(['date', 'instrument']).sort_index()
    close = quotes['clean_close'].unstack('instrument')
    volume = quotes['clean_amount'].unstack('instrument')
    quotes['momentum20'] = close.div(close.shift(20)).sub(1).stack().reindex(quotes.index)
    quotes['vol20'] = close.pct_change(fill_method=None).rolling(20, min_periods=20).std(ddof=0).stack().reindex(quotes.index)
    quotes['amount20'] = volume.rolling(20, min_periods=20).mean().stack().reindex(quotes.index)
    return pins, preparation['calendar'], quotes, decisions, orders


def fees(notional, selling):
    # Positive CNY components, each rounded half up to one fen under the frozen S1 scenario.
    def rounded(amount):
        return np.floor(amount * 100 + 0.5 + 1e-10) / 100
    return (rounded(np.maximum(notional * 0.0005, 5)) + rounded(notional * 0.00001)
            + (rounded(notional * 0.0005) if selling else 0))


def get_lots(raw_price, budget):
    provisional = np.floor(budget / raw_price / 100).clip(lower=0)
    buy_notional = provisional * 100 * raw_price
    return provisional.where(buy_notional.add(fees(buy_notional, False)).le(budget), provisional.sub(1)).clip(lower=0)


def mature_return(row, quotes, cutoff, horizons, slots):
    entry_observed = row['entry_observed'].eq(True) & row['entry_raw_open'].gt(0)
    entry_open = row['entry_raw_open'] * 1.0005
    intended_lots = get_lots(row['signal_raw_close'] * 1.0005, slots)
    up_to_budget = get_lots(entry_open, slots)
    open_capacity = np.floor(row['entry_capacity'] / 100).clip(lower=0)
    lots = pd.concat([intended_lots, up_to_budget, open_capacity], axis=1).min(axis=1, skipna=False)
    buy_unknown = intended_lots.isna() | (~entry_observed | row['entry_buy_block'].isna() |
                                        row['entry_capacity'].isna()) & intended_lots.gt(0)
    buy_no_fill = (intended_lots.eq(0) | row['entry_buy_block'].eq(1) | lots.eq(0)) & ~buy_unknown
    buy_filled = ~(buy_unknown | buy_no_fill)
    buy_value = lots * 100 * entry_open
    cost = buy_value.add(fees(buy_value, False))
    row['prior_affordable_shares'] = intended_lots * 100
    row['buy_proxy_shares'] = (lots * 100).where(buy_filled, 0).where(~buy_unknown)
    row['buy_proxy_cost'] = cost.where(buy_filled, 0).where(~buy_unknown)
    row['buy_proxy_state'] = np.select([buy_unknown, buy_no_fill], ['BUY_UNKNOWN', 'BUY_KNOWN_NO_FILL'], default='BUY_PROXY_FILLED')

    for horizon, day in horizons.items():
        prefix = f'h{horizon}'
        row[f'{prefix}_exit_session'] = day
        mature = day is not None and day <= cutoff
        row[f'{prefix}_mature'] = mature
        endpoint = quotes.loc[day].reindex(row.index) if mature else None
        exit_fields = {'open': 'raw_open', 'gross_open': 'hfq_open', 'factor': 'factor',
                       'sell_block': 'sell_block', 'capacity': 'capacity', 'observed': 'observed'}
        for source, key in exit_fields.items():
            row[f'{prefix}_exit_{key}'] = endpoint[source] if mature else np.nan
        row[f'{prefix}_gross'] = (gross_ratio(row[f'{prefix}_exit_hfq_open'], row['entry_hfq_open'])
                                  if mature else np.nan)
        if not mature:
            row[f'{prefix}_net_status'] = 'IMMATURE'
            row[f'{prefix}_net'] = np.nan
            continue
        sell_open = row[f'{prefix}_exit_raw_open'] * 0.9995
        sell_value = lots * 100 * sell_open
        same_factor = np.isclose(row['entry_factor'], row[f'{prefix}_exit_factor'], rtol=0, atol=1e-7)
        exit_unknown = ~(row[f'{prefix}_exit_observed'].eq(True) & sell_open.gt(0)
                         & row[f'{prefix}_exit_sell_block'].notna() & row[f'{prefix}_exit_capacity'].notna())
        exit_block = row[f'{prefix}_exit_sell_block'].eq(1) | row[f'{prefix}_exit_capacity'].lt(lots * 100)
        usable = buy_filled & same_factor & ~exit_unknown & ~exit_block
        row[f'{prefix}_net_status'] = np.select(
            [buy_unknown, buy_no_fill, exit_unknown, ~same_factor, exit_block],
            ['BUY_UNKNOWN', 'BUY_KNOWN_NO_FILL', 'EXIT_UNKNOWN', 'ACTION_OR_FACTOR_CHANGE', 'EXIT_BLOCKED_OR_CAPACITY'],
            default='PROXY_CLOSED')
        row[f'{prefix}_net'] = ((sell_value - fees(sell_value, True) - cost) / slots).where(usable).mask(buy_no_fill, 0)
        row[f'{prefix}_net_on_spent'] = ((sell_value - fees(sell_value, True)) / cost - 1).where(usable)
    return row


def match_peer(row, label):
    finite = row['vol20'].notna() & row['amount20'].notna()
    candidates = row[finite].copy()
    candidates['vol_group'] = np.ceil(candidates['vol20'].rank(pct=True) * 5)
    candidates['amount_group'] = np.ceil(candidates['amount20'].rank(pct=True) * 5)
    peer = candidates.loc[candidates['rank'] > 10]
    expected = peer.groupby(['vol_group', 'amount_group'])[label].agg(['mean', 'count'])
    expected['mean'] = expected['mean'].where(expected['count'].ge(20))
    matched = candidates.join(expected['mean'], on=['vol_group', 'amount_group'])
    return matched['mean'].reindex(row.index)


def diagnostics(scores, calendar, quotes, decisions, filled, *, source):
    etf = pd.read_parquet(ETF)['open']
    etf.index = etf.index.strftime('%Y-%m-%d')
    benchmark = pd.read_parquet(MA60)['close']
    target_high = benchmark.ge(benchmark.rolling(60, min_periods=60).mean())
    benchmark.index = benchmark.index.strftime('%Y-%m-%d')
    target_high.index = benchmark.index
    positions = {d: i for i, d in enumerate(calendar)}
    rows, daily_summary = [], []
    all_scores = pd.read_parquet(scores)['score']
    if not all_scores.index.is_unique or not np.isfinite(all_scores).all():
        raise ValueError('Frozen scores contain nonfinite or duplicate rows')
    full_cutoff = decisions[-1]['session']
    year_cutoffs = {year: max(d['signal_session'] for d in decisions if d['signal_session'].startswith(year))
                    for year in ('2025', '2026')}
    for decision in decisions:
        entry_day, signal = decision['session'], decision['signal_session']
        observation_day = entry_day if source == 'quarterly' else signal
        year = observation_day[:4]
        if calendar[positions[entry_day] - 1] != signal:
            raise ValueError(f'Nonadjacent signal: {entry_day}')
        signal_prices = quotes.loc[signal]
        entry = quotes.loc[entry_day]
        stock = all_scores.xs(pd.Timestamp(signal), level='datetime').rename('score').reset_index()
        stock = stock.sort_values(['score', 'instrument'], ascending=[False, True]).set_index('instrument')
        stock['rank'] = np.arange(len(stock)) + 1
        stock['score_percentile'] = 1 - (stock['rank'] - 1) / (len(stock) - 1)
        stock['signal_session'], stock['entry_session'] = signal, entry_day
        stock['fold'] = f'{year}Q{(int(observation_day[5:7])-1)//3+1}' if source == 'quarterly' else 'initial'
        stock['is_review'] = decision['rebalance']
        stock['risk_accepts_new'] = decision['risk_accepts_new']
        stock['prior_nav'] = decision.get('prior_nav')
        stock['prior_cash'] = decision.get('prior_cash')
        stock['held_names_n'] = len(decision['held_names'])
        above_average = target_high.get(signal)
        stock['target_exposure'] = (0.5 if above_average else 0.25) if above_average is not None else np.nan
        stock['slot_budget'] = stock['target_exposure'] * 10000
        stock['eligible_rank'] = np.nan
        excluded = {item['instrument']: item['reason'] for item in decision['exclusions'] if 'instrument' in item}
        if source == 'quarterly' and decision['rebalance']:
            ranked = decision['regulatory_ranked_mainboard_candidates']
            if ranked != stock.index.tolist():
                raise ValueError(f'Score sort mismatch: {entry_day}')
            eligible = [code for code in ranked if excluded.get(code) not in SELECTION_EXCLUSIONS]
            if sorted(eligible[:3]) != decision['score_selected_before_affordability']:
                raise ValueError(f'Eligibility mismatch: {entry_day}')
            if float(decision['target_entry_exposure']) != stock['target_exposure'].iloc[0]:
                raise ValueError(f'MA60 target differs: {entry_day}')
            stock['eligible_rank'] = pd.Series(range(1, len(eligible) + 1), index=eligible)
        stock['native_reason'] = pd.Series(excluded, dtype='str')
        stock['native_buy_shares'] = (pd.Series(filled.get(entry_day, {}), dtype='float64').reindex(stock.index).fillna(0)
                                      if source == 'quarterly' else np.nan)
        stock['signal_raw_close'] = signal_prices['close'].where(signal_prices['raw_valid'])
        stock['signal_hfq_close'] = signal_prices['clean_close']
        stock[['vol20', 'momentum20', 'amount20']] = signal_prices[['vol20', 'momentum20', 'amount20']]
        stock['momentum20_pctile'] = stock['momentum20'].rank(pct=True)
        stock['vol20_pctile'] = stock['vol20'].rank(pct=True)
        entry_fields = {'open': 'raw_open', 'gross_open': 'hfq_open', 'factor': 'factor',
                        'buy_block': 'buy_block', 'capacity': 'capacity', 'observed': 'observed'}
        for key, suffix in entry_fields.items():
            stock[f'entry_{suffix}'] = entry[key]
        stock['entry_gap'] = gross_ratio(stock['entry_hfq_open'], stock['signal_hfq_close'])
        index = positions[entry_day]
        endpoint = {h: calendar[index + h] if index + h < len(calendar) else None for h in PERIODS}
        cutoff = full_cutoff if source == 'quarterly' else year_cutoffs[year]
        stock = mature_return(stock, quotes, cutoff, endpoint, stock['slot_budget'])
        stock['h6to10_gross'] = gross_ratio(stock['h10_exit_hfq_open'], stock['h5_exit_hfq_open'])
        stock['h11to20_gross'] = gross_ratio(stock['h20_exit_hfq_open'], stock['h10_exit_hfq_open'])
        top = stock['rank'].le(20)
        if source == 'quarterly':
            top |= stock['eligible_rank'].le(20)
        rows.append(stock.loc[top].reset_index())
        raw_groups = {key: stock['rank'].between(first, last) for key, (first, last) in GROUPS.items()}
        eligible_groups = {f'eligible_{key}': stock['eligible_rank'].between(first, last) for key, (first, last) in GROUPS.items()}
        deciles = np.ceil(stock['rank'] * 10 / len(stock))
        groups = {**raw_groups, **eligible_groups,
                  **{f'decile{i}': deciles.eq(i) for i in range(1, 11)}}
        buyable = stock['prior_affordable_shares'].gt(0)
        for horizon, day in endpoint.items():
            label = f'h{horizon}_gross'
            mature = day is not None and day <= cutoff
            etf_ret = etf.at[day] / etf.at[entry_day] - 1 if mature else np.nan
            stock['peer_matched'] = match_peer(stock, label) if mature else np.nan
            rank_ic = stock['score'].corr(stock[label], method='spearman') if mature else np.nan
            for key, member in groups.items():
                if not member.any():
                    continue
                head = stock.loc[member]
                pool = stock if not key.startswith('eligible_') else stock.loc[stock['eligible_rank'].notna()]
                buyable_return = pool.loc[buyable.reindex(pool.index), label]
                gross = head[label].mean()
                net = head[f'h{horizon}_net'].mean()
                matched = head.loc[head[label].notna() & head['peer_matched'].notna()]
                daily_summary.append({
                    'source': source, 'signal_session': signal, 'entry_session': entry_day,
                    'observation_day': observation_day,
                    'entry_index': index, 'exit_session': day, 'horizon': horizon, 'group': key,
                    'fold': stock['fold'].iloc[0], 'is_review': decision['rebalance'],
                    'risk_accepts_new': decision['risk_accepts_new'], 'mature': mature,
                    'pool_n': len(pool), 'pool_valid_n': pool[label].count(), 'pool_gross': pool[label].mean(),
                    'buyable_n': buyable.reindex(pool.index).sum(), 'buyable_valid_n': buyable_return.count(),
                    'buyable_pool_gross': buyable_return.mean(), 'rank_ic': rank_ic,
                    'selected_n': len(head), 'valid_n': head[label].count(), 'gross': gross,
                    'strict_gross': gross if head[label].count() == len(head) else np.nan,
                    'net_valid_n': head[f'h{horizon}_net'].count(), 'net': net,
                    'strict_net': net if head[f'h{horizon}_net'].count() == len(head) else np.nan,
                    'etf_gross': etf_ret, 'gross_vs_pool': gross - pool[label].mean(),
                    'gross_vs_buyable_pool': gross - buyable_return.mean(), 'gross_vs_etf': gross - etf_ret,
                    'net_vs_etf': (head[f'h{horizon}_net'] - etf_ret * head['buy_proxy_cost'] /
                                   head['slot_budget']).mean() if mature else np.nan,
                    'matched_n': len(matched),
                    'gross_vs_matched_peers': (matched[label] - matched['peer_matched']).mean(),
                    'entry_gap': head['entry_gap'].mean(), 'momentum20_pctile': head['momentum20_pctile'].mean(),
                    'momentum20_top_decile_share': head['momentum20_pctile'].dropna().gt(.9).mean(),
                    'vol20_pctile': head['vol20_pctile'].mean(),
                    'h6to10_gross': head['h6to10_gross'].mean() if horizon == 10 else np.nan,
                    'h11to20_gross': head['h11to20_gross'].mean() if horizon == 20 else np.nan,
                })
    return pd.concat(rows, ignore_index=True), pd.DataFrame(daily_summary)


def block_interval(group, column, block):
    series = group[column].to_numpy()
    n = len(series)
    if np.isfinite(series).sum() < max(4, 2 * block):
        return np.nan, np.nan
    rng = np.random.default_rng(20261208)
    starts = rng.integers(0, n - block + 1, size=(1000, (n + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(1000, -1)[:, :n]
    sampled = series[indices]
    populated = np.isfinite(sampled).sum(axis=1) > 0
    average = np.nanmean(sampled[populated], axis=1)
    return np.quantile(average, [.025, .975])


def summarize(daily):
    sections = {
        'all': daily, 'reviews': daily[daily['is_review']],
        'reviews_risk_allowed': daily[daily['is_review'] & daily['risk_accepts_new']],
    }
    fields = ['strict_gross', 'gross_vs_pool', 'gross_vs_buyable_pool', 'gross_vs_etf', 'strict_net',
              'net_vs_etf', 'gross_vs_matched_peers', 'rank_ic', 'entry_gap', 'momentum20_pctile',
              'momentum20_top_decile_share', 'vol20_pctile', 'h6to10_gross', 'h11to20_gross']
    output = []
    for sampling, table in sections.items():
        date_scopes = {'all': table}
        for period_names in (table['observation_day'].str[:4], table['observation_day'].str[:4] + 'Q' +
                             ((table['observation_day'].str[5:7].astype(int)-1)//3+1).astype(str)):
            date_scopes.update({name: block for name, block in table.groupby(period_names, sort=True)})
        for scope, scope_data in date_scopes.items():
            for (group, horizon), members in scope_data.groupby(['group', 'horizon']):
                members = members.sort_values('entry_index')
                block = 20 if sampling == 'all' else 2
                for col in fields:
                    valid = members.loc[members[col].notna()]
                    if valid.empty:
                        continue
                    observed = valid[col]
                    next_index, independent = 0, 0
                    for index in valid['entry_index']:
                        if index >= next_index:
                            next_index, independent = index + horizon, independent + 1
                    worst = valid.loc[observed.idxmin()]
                    best = valid.loc[observed.idxmax()]
                    q05 = observed.quantile(.05)
                    interval = block_interval(members, col, block)
                    output.append({
                        'sampling': sampling, 'period': scope, 'group': group, 'horizon': horizon, 'metric': col,
                        'total_dates': len(members), 'mature_dates': int(members['mature'].sum()),
                        'valid_dates': len(valid), 'nonoverlapping_dates': independent,
                        'mean': observed.mean(), 'median': observed.median(), 'win_rate': observed.gt(0).mean(),
                        'daily_p05': q05, 'daily_es05': observed[observed <= q05].mean(),
                        'worst': worst[col], 'worst_entry': worst['entry_session'],
                        'best': best[col], 'best_entry': best['entry_session'],
                        'without_best': (observed.sum() - best[col]) / (len(valid) - 1) if len(valid) > 1 else np.nan,
                        'mean_block_low': interval[0], 'mean_block_high': interval[1],
                    })
    return pd.DataFrame(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source', choices=['quarterly', 'initial', 'both'], default='both')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    pins, calendar, quotes, decisions, orders = frozen_inputs(root)
    args.output.mkdir(parents=True, exist_ok=False)
    filled = {}
    for order in orders:
        if order['direction'] == 1:
            filled.setdefault(order['session'], {})[order['instrument']] = order['raw_shares']
    sample = {'quarterly': (QUARTERLY, decisions)} if args.source != 'initial' else {}
    if args.source != 'quarterly':
        # The initial-model 2025 and 2026 statistics are reproduced by signal dates.
        initial_scores = pd.read_parquet(INITIAL, columns=[])
        signal_end = pd.Timestamp('2026-10-29')
        signal_start = pd.Timestamp('2025-01-01')
        signals = initial_scores.index.get_level_values('datetime').unique()
        signals = signals[(signals >= signal_start) & (signals <= signal_end)].strftime('%Y-%m-%d').tolist()
        native_by_day = {d['session']: d for d in decisions}
        calendar_position = {date: i for i, date in enumerate(calendar)}
        initial_context = []
        for signal in signals:
            entry = calendar[calendar_position[signal] + 1]
            original = native_by_day.get(entry, decisions[-1])
            initial_context.append({**original, 'session': entry, 'signal_session': signal, 'rebalance': False})
        sample['initial'] = INITIAL, initial_context
    for source, (scores, contexts) in sample.items():
        head, daily = diagnostics(scores, calendar, quotes, contexts, filled, source=source)
        head.to_parquet(args.output / f'{source}-top20.parquet', index=False, compression='zstd')
        head.loc[head['is_review']].to_csv(args.output / f'{source}-review-top20.csv', index=False)
        daily.to_csv(args.output / f'{source}-daily.csv', index=False)
        summarize(daily).to_csv(args.output / f'{source}-summary.csv', index=False)
    versions = {p.name: verify(p) for p in args.output.iterdir()}
    (args.output/'receipt.json').write_text(json.dumps({'inputs': pins, 'outputs': versions,
                                                       'market_history_first_available_clock': 'UNKNOWN',
                                                       'external_order_transmission': False,
                                                       'model_fits': 0}, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
