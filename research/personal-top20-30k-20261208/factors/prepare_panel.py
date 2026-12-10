"""Materialize causal daily inputs and H3/H5 session mappings without evaluating outcomes."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd


WARMUP_START = '2024-11-29'
SIGNAL_START, SIGNAL_END = '2025-01-02', '2026-10-29'
QUOTE_END = '2026-11-02'
KEYS = ['date', 'instrument']
FEATURES = ['r1', 'r3', 'r5', 'r20', 'vol20', 'log_amount_ratio20']
DAILY_COLUMNS = [*KEYS, 'hfq_open', 'candidate', 'adjustment_valid', 'raw_valid',
                 'score_eligible', 'is_st', 'tradestatus', 'initial_listing']
SOURCES = {
    'preparation': ('personal-p2-20261114-v1/inputs/preparation/market-preparation.json',
                    '2756ed6970571c14271ca4821c63a24b7fb68ae05bfabf16f1f0788e74b6225e'),
    'daily': ('personal-profit-research-20261208/heads/inputs/daily-inputs.parquet',
              'cddd2cb617844438ef42eb7bfcf8079c4546c0ccad39b82dbd7d2bb0e28fe117'),
    'raw': ('personal-profit-research-20261208/heads/inputs/frozen-quotes.parquet',
            'af832af75fb5bfad4ef11ad61efd196a7179e1e1a5b15268bfaff0f10f9fa097'),
    'etf': ('personal-long-term-profit-20261121-v1/baseline-inputs/hu-shen-300-hfq-open.parquet',
            '96452fc881faf592af9d47b94f6afe0694b3242b9de1fd54f11bd234255a3db3'),
    'm4': ('personal-p3-20261116-recovery-v1/quarterly-models-actual-v1/merged/M4/predictions.parquet',
           '2aeaab15c978718423b229d8d9c90cae537bfb4be6a9b9dde4373951a729ff67'),
}


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def build_clock(calendar, start, end, cutoff):
    if sorted(set(calendar)) != calendar:
        raise ValueError('Trading calendar is duplicated or out of order')
    rows = []
    for i, signal in enumerate(calendar):
        if start <= signal <= end:
            endpoints = [calendar[i + offset] if i + offset < len(calendar) and calendar[i + offset] <= cutoff
                         else None for offset in (1, 4, 6)]
            rows.append((signal, *endpoints))
    return pd.DataFrame(rows, columns=['signal_session', 'entry_session', 'h3_exit_session', 'h5_exit_session'])


def join_quotes(daily, raw):
    frame = raw.merge(daily, on=KEYS, how='outer', validate='one_to_one', indicator=True, suffixes=('', '_daily'))
    if not frame['_merge'].eq('both').all():
        raise ValueError('Frozen quote key mismatch')
    paired = ['hfq_open', 'raw_valid', 'adjustment_valid', 'tradestatus']
    for name in paired:
        daily_column = frame[name + '_daily']
        price_column = frame[name]
        if not (price_column.eq(daily_column) | (price_column.isna() & daily_column.isna())).all():
            raise ValueError(f'Frozen control mismatch: {name}')
    return frame.drop(columns=['_merge', *(name + '_daily' for name in paired)])


def build_features(quotes, calendar):
    features = quotes.set_index(KEYS).sort_index()
    quoted = features['raw_valid'].eq(True) & features['tradestatus'].eq('1')
    adjustment_valid = quoted & features['adjustment_valid'].eq(True)
    close = features['hfq_close'].where(adjustment_valid & features['hfq_close'].gt(0)
                                       & np.isfinite(features['hfq_close']))
    amount = features['amount'].where(quoted & features['amount'].gt(0) & np.isfinite(features['amount']))
    close = close.unstack('instrument').reindex(calendar)
    amount = amount.unstack('instrument').reindex(calendar)
    features['r1'] = close.pct_change(fill_method=None).stack().reindex(features.index)
    for name, periods in (('r3', 3), ('r5', 5), ('r20', 20)):
        features[name] = close.pct_change(periods=periods, fill_method=None).stack().reindex(features.index)
    volatility = close.pct_change(fill_method=None).rolling(20, min_periods=20).std(ddof=0)
    features['vol20'] = volatility.stack().reindex(features.index)
    amount_prior_mean = amount.shift(1).rolling(20, min_periods=20).mean()
    features['log_amount_ratio20'] = np.log(amount / amount_prior_mean).stack().reindex(features.index)
    features['signal_raw_close'] = features['close'].where(quoted & features['close'].gt(0)
                                                          & np.isfinite(features['close']))
    return features.reset_index().rename(columns={'date': 'signal_session'})


def materialize(workspace, output):
    source_paths = {key: workspace / path for key, (path, _) in SOURCES.items()}
    pins = {}
    for key, path in source_paths.items():
        value = digest(path)
        if value != SOURCES[key][1]:
            raise ValueError(f'Frozen hash mismatch: {key}')
        pins[key] = {'path': str(path), 'sha256': value, 'bytes': path.stat().st_size}
    preparation = json.loads(source_paths['preparation'].read_bytes())
    calendar = preparation['calendar']
    quote_calendar = [day for day in calendar if WARMUP_START <= day <= QUOTE_END]
    if quote_calendar[0] != WARMUP_START or quote_calendar[-1] != QUOTE_END:
        raise ValueError('Unexpected quote coverage in the frozen preparation')
    clock = build_clock(calendar, SIGNAL_START, SIGNAL_END, SIGNAL_END)
    daily = pd.read_parquet(source_paths['daily'], columns=DAILY_COLUMNS,
                            filters=[('date', '>=', WARMUP_START), ('date', '<=', QUOTE_END)])
    raw = pd.read_parquet(source_paths['raw'])
    if sorted(raw['date'].unique()) != quote_calendar:
        raise ValueError('Frozen quote calendar mismatch')
    instruments = sorted(preparation['mainboard_instruments'])
    if sorted(raw['instrument'].unique()) != instruments or len(raw) != len(instruments) * len(quote_calendar):
        raise ValueError('Frozen quote grid mismatch')
    joined = join_quotes(daily, raw)
    features = build_features(joined, quote_calendar)
    selected = ['signal_session', 'instrument', 'candidate', 'score_eligible', 'is_st', 'initial_listing',
                'signal_raw_close', *FEATURES]
    features = features.loc[features['signal_session'].isin(clock['signal_session']), selected]
    output.mkdir(parents=True, exist_ok=False)
    features.to_parquet(output / 'features.parquet', index=False, compression='zstd')
    clock.to_parquet(output / 'clock.parquet', index=False, compression='zstd')
    receipt = {
        'inputs': pins,
        'outputs': {name: digest(output / name) for name in ('features.parquet', 'clock.parquet')},
        'market_history_first_available_clock': 'UNKNOWN',
        'decision_range': [clock.iloc[0].signal_session, clock.iloc[-1].signal_session],
        'quote_range': [quote_calendar[0], quote_calendar[-1]],
        'quote_rows': len(joined),
        'mainboard_instruments': len(instruments),
        'decision_sessions': len(clock),
        'decision_rows': len(features),
        'score_eligible_rows': int(features['score_eligible'].eq(True).sum()),
        'h3_clock_mature_sessions_in_development': int(clock['h3_exit_session'].notna().sum()),
        'h5_clock_mature_sessions_in_development': int(clock['h5_exit_session'].notna().sum()),
        'feature_non_null_eligible': {name: int(features.loc[features['score_eligible'].eq(True), name].notna().sum())
                                      for name in ['signal_raw_close', *FEATURES]},
        'screened_candidates': 0,
        'model_fits': 0,
        'future_return_values_materialized': False,
        'live_trading_enabled': False,
    }
    (output / 'source-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return receipt


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--workspace', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(materialize(args.workspace, args.output), indent=2))


if __name__ == '__main__':
    main()
