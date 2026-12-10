"""Compare frozen factor scores on mature, next-open, four-slot labels."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_scores import NAMES, candidates, native_scores
from prepare_panel import SOURCES, digest
from slot_labels import evaluation_inputs, lots_affordable, slot_outcomes


BLOCKS = [('initial_development', '2025-01-02', '2025-06-30'),
          ('roll_2025Q3', '2025-07-01', '2025-09-30'), ('roll_2025Q4', '2025-10-01', '2025-12-31'),
          ('roll_2026Q1', '2026-01-01', '2026-03-31'), ('roll_2026Q2', '2026-04-01', '2026-06-30'),
          ('roll_2026Q3Q4', '2026-07-01', '2026-10-29'), ('reserved_tail', '2026-11-02', '2026-12-07')]


def compare_source_controls(runtime, frozen_path):
    fields = ['buy_block', 'sell_block', 'capacity']
    frozen = pd.read_parquet(frozen_path, columns=['date', 'instrument', *fields],
                             filters=[('date', '>=', '2025-01-02'), ('date', '<=', '2026-10-29')])
    comparison = runtime[['date', 'instrument', *fields]].merge(
        frozen, on=['date', 'instrument'], how='outer', validate='one_to_one', indicator=True, suffixes=('', '_frozen'))
    if not comparison['_merge'].eq('both').all():
        raise ValueError('Frozen and regenerated trade-control key sets differ')
    mismatches = {field: int((~comparison[field].eq(comparison[field + '_frozen'])).sum()) for field in fields}
    if any(mismatches.values()):
        raise ValueError(f'Frozen and regenerated opening trade controls differ: {mismatches}')
    return mismatches


def select(rows, rankings, budget):
    ranked = rankings.rename(columns={'signal_date': 'signal_session', 'symbol': 'instrument'}).merge(
        rows[['signal_session', 'instrument', 'signal_raw_close']], on=['signal_session', 'instrument'],
        how='left', validate='many_to_one')
    intended = lots_affordable(ranked['signal_raw_close'] * 1.0005, budget)
    return ranked.loc[intended > 0].sort_values(['model_id', 'signal_session', 'rank'], kind='stable').groupby(
        ['model_id', 'signal_session'], sort=False).head(4)


def clock_with_blocks(clock, horizon):
    current = clock[['signal_session', f'h{horizon}_exit_session']].copy().reset_index(drop=True)
    current['phase'] = current.index % horizon
    current['block'] = ''
    for name, start, end in BLOCKS:
        mask = current['signal_session'].between(start, end) & current[f'h{horizon}_exit_session'].le(end)
        current.loc[mask.fillna(False), 'block'] = name
    return current.loc[current['block'].ne(''), ['signal_session', 'block', 'phase']]


def daily_results(clock, selected, outcomes, horizon, slip_bp, methods, budget):
    labels = pd.concat([selected.reset_index(drop=True), outcomes.reset_index(drop=True)], axis=1)
    labels = labels.merge(clock, on='signal_session', validate='many_to_one')
    labels['entry_fill'] = labels['entered_shares'].gt(0)
    labels['known'] = labels['net_cny'].notna() & labels['etf_cny'].notna()
    grouped = labels.groupby(['model_id', 'signal_session'], sort=True)
    aggregates = grouped.agg(selected=('instrument', 'size'), sent=('entry_fill', 'sum'), known=('known', 'sum'),
                             spent=('buy_cost_cny', 'sum'), stock_cny=('net_cny', 'sum'), etf_cny=('etf_cny', 'sum'))
    dates = pd.MultiIndex.from_product([methods, clock['signal_session']], names=['model_id', 'signal_session'])
    aggregates = aggregates.reindex(dates, fill_value=0).reset_index().merge(clock, on='signal_session',
                                                                               validate='many_to_one')
    complete = aggregates['selected'].eq(aggregates['known'])
    aggregates['stock_cny'] = aggregates['stock_cny'].where(complete)
    aggregates['etf_cny'] = aggregates['etf_cny'].where(complete)
    aggregates['net_excess_cny'] = aggregates['stock_cny'] - aggregates['etf_cny']
    aggregates['horizon'] = horizon
    aggregates['slip_bp'] = slip_bp
    aggregates['budget'] = budget
    return aggregates, labels


def summarize(daily):
    records = []
    for (model_id, horizon, slip_bp), group in daily.groupby(['model_id', 'horizon', 'slip_bp']):
        scopes = [(key, frame) for key, frame in group.groupby('block')]
        scopes.append(('development_oos', group.loc[group['block'].str.startswith('roll')]))
        for scope, frame in scopes:
            observed = frame.loc[frame['net_excess_cny'].notna()]
            values = observed['net_excess_cny']
            phases = observed.groupby('phase').net_excess_cny.mean()
            finite = len(observed)
            records.append({'model_id': model_id, 'horizon': horizon, 'slip_bp': slip_bp, 'scope': scope,
                            'dates': len(frame), 'complete_dates': finite, 'filled_seats': int(frame['sent'].sum()),
                            'selected_seats': int(frame['selected'].sum()), 'net_cny_mean': observed['stock_cny'].mean(),
                            'etf_cny_mean': observed['etf_cny'].mean(), 'excess_cny_mean': values.mean(),
                            'excess_cny_ex_best_mean': (values.sum() - values.max()) / (finite - 1) if finite > 1 else np.nan,
                            'win_rate': values.gt(0).mean(), 'mean_cash_before_exit_cny': 30_000 - observed['spent'].mean(),
                            'nonoverlap_phase_min_cny': phases.min(), 'nonoverlap_phase_max_cny': phases.max()})
    return pd.DataFrame(records)


def decision(summary):
    results = []
    for name in NAMES:
        subset = summary.loc[summary['model_id'].eq(name) & summary['horizon'].eq(5)]
        base = subset.loc[subset['slip_bp'].eq(5) & subset['scope'].eq('development_oos')].iloc[0]
        stress = subset.loc[subset['slip_bp'].eq(10) & subset['scope'].eq('development_oos')].iloc[0]
        positive_blocks = int((subset['slip_bp'].eq(5) & subset['scope'].str.startswith('roll')
                               & subset['excess_cny_mean'].gt(0)).sum())
        data_sufficient = base.complete_dates / base.dates >= .90 and base.filled_seats >= 4 * base.dates * .25
        passes = bool(data_sufficient and positive_blocks >= 3 and base.excess_cny_mean > 0 and
                      base.excess_cny_ex_best_mean > 0 and stress.excess_cny_mean > 0)
        results.append({'model_id': name, 'development_h5_positive_blocks': positive_blocks,
                        'development_h5_excess_cny': base.excess_cny_mean,
                        'development_h5_ex_best_cny': base.excess_cny_ex_best_mean,
                        'development_h5_stress_cny': stress.excess_cny_mean, 'coverage_sufficient': bool(data_sufficient),
                        'shortlist_eligible': passes})
    return results


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--features', type=Path, required=True)
    cli.add_argument('--clock', type=Path, required=True)
    cli.add_argument('--controls', type=Path, required=True)
    cli.add_argument('--etf', type=Path, required=True)
    cli.add_argument('--m4', type=Path)
    cli.add_argument('--frozen-raw', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    paths = {key: value for key, value in vars(args).items() if key != 'output' and value is not None}
    pins = {key: digest(path) for key, path in paths.items()}
    if any(pins[key] != SOURCES[key][1] for key in ('m4', 'raw') if key in pins):
        raise ValueError('Frozen model or raw artifact fingerprint mismatch')
    features = pd.read_parquet(args.features)
    clock = pd.read_parquet(args.clock)
    controls = pd.read_parquet(args.controls)
    etf = pd.read_parquet(args.etf)['open']
    etf.index = pd.to_datetime(etf.index).strftime('%Y-%m-%d')
    mismatch_counts = compare_source_controls(controls, args.frozen_raw) if args.frozen_raw else None
    scores = candidates(features)
    rankings = [native_scores(scores, name, 'static') for name in NAMES]
    if args.m4:
        m4 = pd.read_parquet(args.m4).reset_index().rename(columns={'datetime': 'signal_session', 'score': 'M4'})
        m4['signal_session'] = pd.to_datetime(m4['signal_session']).dt.strftime('%Y-%m-%d')
        rankings.append(native_scores(m4, 'M4', 'frozen_quarterly_m4'))
    all_methods = list(NAMES) + (['M4'] if args.m4 else [])
    selected = select(features, pd.concat(rankings, ignore_index=True), 6000)
    day_frames, slot_frames = [], []
    for horizon in (3, 5):
        window = clock_with_blocks(clock, horizon)
        subset = selected.loc[selected['signal_session'].isin(window['signal_session'])]
        inputs = evaluation_inputs(subset, clock, controls, etf, horizon)
        for slip in (5, 10):
            outputs = slot_outcomes(inputs, budget=6000, slip_bp=slip)
            day, slots = daily_results(window, inputs[subset.columns], outputs, horizon, slip, all_methods, 6000)
            day_frames.append(day)
            slot_frames.append(slots.assign(horizon=horizon, slip_bp=slip))
    daily = pd.concat(day_frames, ignore_index=True)
    summary = summarize(daily)
    enough_development = summary['scope'].eq('development_oos') & summary['dates'].gt(0)
    findings = decision(summary) if enough_development.any() else []
    args.output.mkdir(parents=True, exist_ok=False)
    daily.to_csv(args.output / 'daily.csv', index=False)
    summary.to_csv(args.output / 'summary.csv', index=False)
    pd.concat(slot_frames, ignore_index=True).to_parquet(args.output / 'slots.parquet', index=False, compression='zstd')
    receipt = {'inputs_sha256': pins, 'control_mismatch_counts': mismatch_counts,
               'out_of_sample_development_gates': findings,
               'outputs_sha256': {name: digest(args.output / name) for name in ('daily.csv', 'summary.csv', 'slots.parquet')},
               'etf_reference': 'MATCHED_CNY_AT_HFQ_OPEN_BEFORE_ETF_FEES', 'model_fits': 0,
               'live_trading_enabled': False}
    (args.output / 'screen-receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
