"""Evaluate pinned rank groups with original HFQ opens on a single session calendar."""

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from export_archived import ACCOUNT, MODEL, ROOT, read, sha
from score_continuation import HEAD, accepted_bundles

OFFICIAL = ROOT / 'qtrade-unified-daily/versions/2026-11-20'
TRAIN_SOURCE = ROOT / 'qtrade-unified-daily/versions/2026-11-13'
GROUPS = {'rank_01_04': (1, 4), 'rank_05_10': (5, 10), 'rank_11_20': (11, 20), 'rank_01_20': (1, 20)}
COLS = ['date', 'candidate', 'raw_valid', 'adjustment_valid', 'hfq_open', 'open', 'is_st',
        'tradestatus', 'buy_eligible', 'sell_eligible', 'limit_up', 'limit_down']
LIMIT_CASH = 6000


def checked_read(path, pin, columns, filters=None):
    assert path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256'], path
    return pd.read_parquet(path, columns=columns, filters=filters)


def positive(value):
    return value is not None and math.isfinite(value) and value > 0


def adjusted_open(row):
    if row is not None and row.candidate is True and row.adjustment_valid is True and positive(row.hfq_open):
        return row.hfq_open
    return math.nan


def entry_check(row, commission, min_fee):
    if row is None:
        return 'MISSING_ENTRY_ROW'
    if row.tradestatus == '0':
        return 'SUSPENDED'
    if row.is_st == '1':
        return 'ST'
    if not (row.candidate is True and row.raw_valid is True and row.tradestatus == '1'
            and row.is_st == '0' and positive(row.open) and positive(row.limit_up)):
        return 'INELIGIBLE_OR_UNVERIFIED_OPEN'
    if row.open >= row.limit_up:
        return 'AT_UPPER_LIMIT'
    if row.buy_eligible is not True:
        return 'SOURCE_BUY_INELIGIBLE'
    notional = 100 * row.open
    if notional + max(min_fee, commission * notional) > LIMIT_CASH:
        return 'LOT_UNAFFORDABLE'
    return 'BUYABLE_PROXY'


def exit_check(row):
    return bool(row is not None and row.candidate is True and row.raw_valid is True
                and row.sell_eligible is True and row.tradestatus == '1'
                and positive(row.open) and positive(row.limit_down) and row.open > row.limit_down)


def file_index(root):
    manifest = read(root / 'manifest.json')
    assert sha(root / 'contract.json') == manifest['contract_sha256']
    return manifest


class Market:
    def __init__(self, profile):
        self.contract = read(OFFICIAL / 'contract.json')
        self.manifest = file_index(OFFICIAL)
        self.original_manifest = file_index(TRAIN_SOURCE)
        self.sessions = self.contract['sessions'] + [day for day in profile['calendar'] if day > self.contract['end']]
        assert self.sessions == sorted(set(self.sessions))
        self.session_position = {day: position for position, day in enumerate(self.sessions)}
        self.shared = {day: (bundle, manifest) for day, bundle, manifest, _, _ in accepted_bundles(profile)}
        self.etf = {}
        for root, manifest, upper in ((TRAIN_SOURCE, self.original_manifest, '2026-11-13'),
                                      (OFFICIAL, self.manifest, self.contract['end'])):
            name = 'benchmark/sh.510300.parquet'
            bars = checked_read(root / name, manifest['files'][name], ['date', 'adjustment_valid', 'hfq_open'])
            self.etf.update({row.date: row.hfq_open for row in bars.itertuples() if row.date <= upper
                             and row.adjustment_valid and positive(row.hfq_open) and row.date not in self.etf})
        self.etf_pins = {}
        for day, (bundle, manifest) in self.shared.items():
            if day <= self.contract['end']:
                continue
            path = Path(bundle['root']) / 'benchmark-observation.json'
            pin = sha(path)
            if manifest.get('benchmark_observation_sha256'):
                assert pin == manifest['benchmark_observation_sha256']
            report = read(path)
            if report['state'] != 'OBSERVED':
                continue
            current = [row for row in report['observations']['hfq']['rows'] if row['date'] == day]
            if len(current) == 1 and current[0]['tradestatus'] == '1' and positive(float(current[0]['open'])):
                self.etf[day] = float(current[0]['open'])
                self.etf_pins[day] = pin

    @lru_cache(maxsize=None)
    def series(self, symbol, source):
        code = symbol[:2].lower() + '.' + symbol[2:]
        root, manifest = (TRAIN_SOURCE, self.original_manifest) if source == 'original' else (OFFICIAL, self.manifest)
        name = f'daily/{code}.parquet'
        pin = manifest['files'].get(name)
        if pin is None:
            return {}
        filters = [('date', '>=', '2024-01-01' if source == 'original' else '2026-11-16')]
        data = checked_read(root / name, pin, COLS, filters=filters)
        assert data['date'].is_unique
        return {row.date: row for row in data.itertuples(index=False, name='Bar')}

    @lru_cache(maxsize=None)
    def bar(self, day, symbol):
        if day <= '2026-11-13':
            return self.series(symbol, 'original').get(day)
        if day <= self.contract['end']:
            return self.series(symbol, 'official').get(day)
        bundle, manifest = self.shared[day]
        name = manifest['daily_files'].get(symbol)
        if name is None:
            return None
        data = checked_read(Path(bundle['root']) / name, manifest['files'][name], COLS, filters=[('date', '=', day)])
        assert len(data) <= 1, (day, symbol)
        return next(data.itertuples(index=False, name='Bar'), None)


def detail(candidates, market, fees):
    result = []
    for row in candidates.itertuples(index=False):
        offset = market.session_position[row.signal_date]
        entry_day, exit_day = (market.sessions[offset + n] for n in (1, 6))
        mature = exit_day <= HEAD
        enter = market.bar(entry_day, row.symbol) if entry_day <= HEAD else None
        leave = market.bar(exit_day, row.symbol) if mature else None
        entry_hfq, exit_hfq = adjusted_open(enter), adjusted_open(leave)
        held = exit_hfq / entry_hfq - 1 if positive(entry_hfq) and positive(exit_hfq) else math.nan
        etf_entry, etf_exit = (market.etf.get(day) for day in (entry_day, exit_day))
        benchmark = etf_exit / etf_entry - 1 if mature and positive(etf_entry) and positive(etf_exit) else math.nan
        result.append({**row._asdict(), 'calendar_position': offset, 'entry_date': entry_day, 'exit_date': exit_day,
                       'market_mature': mature, 'entry_check': entry_check(enter, *fees), 'exit_sellable': exit_check(leave),
                       'entry_hfq_open': entry_hfq, 'exit_hfq_open': exit_hfq,
                       'gross_h5': held, 'etf_h5': benchmark})
    return pd.DataFrame(result)


def contributions(frame, group):
    if group == 'buyable_four':
        selection = frame.loc[frame['entry_check'].eq('BUYABLE_PROXY')].groupby('signal_date').head(4).copy()
        seats = 4
    else:
        first, last = GROUPS[group]
        selection = frame.loc[frame['rank'].between(first, last)].copy()
        seats = last - first + 1
    selection['contribution'] = selection['gross_h5'] / seats
    return selection, seats


def block_interval(values):
    if len(values) < 30:
        return None
    block = 10
    rng = np.random.default_rng(20261208)
    indices = rng.integers(0, len(values), size=(4000, math.ceil(len(values) / block)))
    samples = (indices[..., None] + np.arange(block)) % len(values)
    paths = values[samples.reshape(4000, -1)[:, :len(values)]].mean(axis=1)
    return list(map(float, np.quantile(paths, [.025, .975])))


def summarize(frame, group):
    observed = frame.loc[frame['market_mature']].groupby('signal_date', sort=True)
    market_days = observed['etf_h5'].first().rename('etf')
    calendar_positions = observed['calendar_position'].first()
    chosen, seats = contributions(frame.loc[frame['market_mature']], group)
    batches = chosen.groupby('signal_date')
    counts = batches['gross_h5'].agg(['size', 'count']).reindex(market_days.index, fill_value=0)
    complete = counts['size'].eq(counts['count']) & market_days.notna()
    if group != 'buyable_four':
        complete &= counts['size'].eq(seats)
    gross = batches['contribution'].sum(min_count=1).reindex(market_days.index)
    if group == 'buyable_four':
        gross.loc[counts['size'].eq(0)] = 0.0
    gross = gross.loc[complete]
    excess = gross - market_days.loc[complete]
    chosen = chosen.loc[chosen['signal_date'].isin(gross.index)]
    metrics = {
        'source_signal_dates': frame['signal_date'].nunique(), 'calendar_mature_dates': len(market_days),
        'paired_complete_dates': len(gross), 'missing_candidate_h5_selected': int((counts['size'] - counts['count']).sum()),
        'missing_etf_dates': int(market_days.isna().sum()),
        'mature_dates_with_fewer_than_all_bought': int(counts['size'].lt(seats).sum()),
        'selected_eligible_for_exit': int(chosen['exit_sellable'].sum()), 'selected_count': len(chosen),
    }
    if gross.empty:
        return metrics, pd.DataFrame()
    best = excess.idxmax()
    by_symbol = chosen.groupby('symbol')['contribution'].sum()
    biggest = by_symbol.idxmax() if not by_symbol.empty else None
    least = by_symbol.idxmin() if not by_symbol.empty else None
    chosen_with_symbol = chosen.loc[chosen['symbol'].eq(biggest)]
    best_gross = gross.idxmax()
    event = chosen.loc[chosen['contribution'].idxmax()] if not chosen.empty else None
    phase_means = excess.groupby(calendar_positions.loc[excess.index] % 5).agg(['count', 'mean'])
    metrics.update({
        'gross_h5_mean': float(gross.mean()), 'gross_h5_median': float(gross.median()),
        'etf_h5_mean': float(market_days.loc[complete].mean()), 'etf_excess_h5_mean': float(excess.mean()),
        'etf_excess_positive_fraction': float(excess.gt(0).mean()),
        'etf_excess_block10_bootstrap_95pct': block_interval(excess.to_numpy()),
        'etf_excess_nonoverlap_5phase': {str(k): {'n': int(v['count']), 'mean': float(v['mean'])} for k, v in phase_means.iterrows()},
        'best_etf_excess_day': best, 'best_etf_excess_day_value': float(excess.loc[best]),
        'etf_excess_without_best_day': float(excess.drop(best).mean()) if len(excess) > 1 else None,
        'best_gross_day': best_gross, 'best_gross_day_value': float(gross.loc[best_gross]),
        'etf_excess_without_best_gross_day': float(excess.drop(best_gross).mean()) if len(excess) > 1 else None,
        'best_symbol_by_total_gross_contribution': biggest,
        'best_symbol_observations': len(chosen_with_symbol),
        'best_symbol_mean_gross_contribution': float(by_symbol.loc[biggest] / len(gross)) if biggest else None,
        'etf_excess_with_best_symbol_replaced_by_cash': float(excess.mean() - by_symbol.loc[biggest] / len(gross)) if biggest else None,
        'worst_symbol_by_total_gross_contribution': least,
        'worst_symbol_mean_gross_contribution': float(by_symbol.loc[least] / len(gross)) if least else None,
        'largest_single_positive_observation': ({'signal_date': event.signal_date, 'symbol': event.symbol,
                                                  'gross_contribution': float(event.contribution)} if event is not None else None),
    })
    daily = pd.concat([gross.rename('gross_h5'), market_days.loc[complete], excess.rename('excess_h5'),
                       counts.loc[complete, 'size'].rename('selected_seats')], axis=1).reset_index()
    return metrics, daily


def from_csv(root, name):
    return pd.read_csv(root / f'{name}.csv', float_precision='round_trip')


def main(root, output, include_walk, continuation):
    output.mkdir(parents=True, exist_ok=False)
    profile = read(ACCOUNT / 'config.json')
    fees = (float(profile['fees']['buy_commission']), float(profile['fees']['minimum_commission']))
    markets = Market(profile)
    archive = root / 'archive-v2'
    archive_names = ('archived_test_mainboard', 'archived_test_full', 'archived_valid_mainboard', 'paper_prospective')
    archive_pins = {str(path): sha(path) for name in archive_names for path in [archive / f'{name}.csv']}
    data = {name: from_csv(archive, name) for name in archive_names}
    if include_walk:
        for scope in ('mainboard', 'full'):
            walk = from_csv(root / 'walk-v3', f'walk_{scope}')
            data[f'walk_2024_2025_{scope}'] = walk.loc[walk['signal_date'].lt('2026-01-01')]
            data[f'walk_2026_{scope}'] = walk.loc[walk['signal_date'].ge('2026-01-01')]
    if continuation:
        shared = from_csv(root / continuation, 'continued_candidates')
        data['frozen_contiguous_mainboard'] = pd.concat([data['archived_test_mainboard'], shared], ignore_index=True)
        data['shared_restored_mainboard'] = shared.loc[shared['score_source'].eq('RESEARCH_RESTORED_SHARED_CLOSE')]
    receipt = {'live_trading_enabled': False, 'label': 'HFQ_OPEN(t+6) / HFQ_OPEN(t+1) - 1',
               'cash_per_buyable_seat_cny': LIMIT_CASH, 'market_head': HEAD,
               'source_archive_sha256': archive_pins,
               'source_walk_receipt_sha256': sha(root / 'walk-v3/walk_receipt.json') if include_walk else None,
               'source_continued_dates_sha256': sha(root / continuation / 'continued_candidates.csv') if continuation else None,
               'official_manifest_sha256': sha(OFFICIAL / 'manifest.json'),
               'original_manifest_sha256': sha(TRAIN_SOURCE / 'manifest.json'),
               'shared_manifest_sha256': {day: bundle['manifest_pin'] for day, (bundle, _) in markets.shared.items()},
               'shared_benchmark_sha256': markets.etf_pins, 'cohorts': {}}
    comparisons = []
    for name, candidates in data.items():
        assert not candidates.duplicated(['signal_date', 'rank']).any()
        evaluated = detail(candidates, markets, fees)
        if name == 'archived_test_mainboard':
            labels = pd.read_parquet(MODEL / 'inputs/eligibility-labels.parquet', columns=['label', 'label_endpoint']).reset_index()
            labels['signal_date'] = labels['datetime'].dt.strftime('%Y-%m-%d')
            labeled = evaluated.loc[evaluated['exit_date'].le('2026-11-13')].merge(
                labels.rename(columns={'instrument': 'symbol'}), on=['signal_date', 'symbol'], how='left', validate='one_to_one')
            np.testing.assert_allclose(labeled['gross_h5'], labeled['label'], rtol=0, atol=0, equal_nan=True)
            receipt['archived_h5_original_price_equality_rows'] = len(labeled)
        evaluated.to_csv(output / f'{name}-detail.csv', index=False, float_format='%.17g')
        receipt['cohorts'][name] = {'entry_checks': evaluated.loc[evaluated['market_mature'], 'entry_check'].value_counts().to_dict(),
                                    'groups': {}}
        group_names = list(GROUPS) if name.endswith('_full') else [*GROUPS, 'buyable_four']
        for group in group_names:
            stats, daily = summarize(evaluated, group)
            receipt['cohorts'][name]['groups'][group] = stats
            if not daily.empty:
                comparisons.append(daily.assign(cohort=name, group=group))
        print(name, {g: round(v.get('etf_excess_h5_mean', 0) * 100, 3)
                     for g, v in receipt['cohorts'][name]['groups'].items()}, flush=True)
    daily_panel = pd.concat(comparisons, ignore_index=True)
    daily_panel.to_csv(output / 'h5_daily.csv', index=False, float_format='%.17g')
    contrasts = {'head_vs_middle': ('rank_01_04', 'rank_05_10'), 'head_vs_lower': ('rank_01_04', 'rank_11_20'),
                 'buyable_vs_lower': ('buyable_four', 'rank_11_20')}
    for name, section in daily_panel.groupby('cohort', sort=False):
        aligned = section.pivot(index='signal_date', columns='group', values='gross_h5')
        paired = {}
        for test, (first, second) in contrasts.items():
            if first in aligned:
                comparison = (aligned[first] - aligned[second]).dropna()
                paired[test] = {'n': len(comparison), 'mean': float(comparison.mean()),
                                'block10_bootstrap_95pct': block_interval(comparison.to_numpy())}
        receipt['cohorts'][name]['same_dates_rank_comparisons'] = paired
    (output / 'h5_summary.json').write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), 'walk' in sys.argv[3:], next((v for v in sys.argv[3:] if v.startswith('continued-')), None))
