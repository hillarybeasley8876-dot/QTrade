"""Apply the five preregistered static score definitions to a frozen input panel."""

from argparse import ArgumentParser
import json
from pathlib import Path

import pandas as pd

from prepare_panel import digest


NAMES = ('legacy_reversal5', 'momentum20', 'momentum_pullback', 'volume_confirmation', 'tempered_reversal')


def candidates(features):
    rows = features.loc[features['score_eligible'].eq(True)].copy()
    grouped = rows.groupby('signal_session')
    momentum = grouped['r20'].rank(pct=True)
    reverse3 = grouped['r3'].rank(pct=True, ascending=False)
    reverse5 = grouped['r5'].rank(pct=True, ascending=False)
    lowvol = grouped['vol20'].rank(pct=True, ascending=False)
    volume = grouped['log_amount_ratio20'].rank(pct=True)
    rows['legacy_reversal5'] = -rows['r5']
    rows['momentum20'] = rows['r20']
    rows['momentum_pullback'] = (.5 * (momentum + reverse5)).where(rows['r20'].gt(0) & rows['r5'].le(0))
    rows['volume_confirmation'] = (.5 * (momentum + volume)).where(rows['r20'].gt(0) & rows['r1'].ge(0))
    rows['tempered_reversal'] = .5 * reverse3 + .25 * momentum + .25 * lowvol
    return rows


def native_scores(rows, factor, source, top=20):
    order = rows.loc[rows[factor].notna(), ['signal_session', 'instrument', factor]].sort_values(
        ['signal_session', factor, 'instrument'], ascending=[True, False, True], kind='stable')
    order['rank'] = order.groupby('signal_session').cumcount() + 1
    order = order.loc[order['rank'].le(top)].rename(
        columns={'signal_session': 'signal_date', 'instrument': 'symbol', factor: 'score'})
    order['model_id'] = factor
    order['score_source'] = source
    return order[['signal_date', 'symbol', 'rank', 'score', 'model_id', 'score_source']]


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--features', type=Path, required=True)
    cli.add_argument('--features-sha256', required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if digest(args.features) != args.features_sha256:
        raise ValueError('Factor input checksum mismatch')
    panel = candidates(pd.read_parquet(args.features))
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {'features_sha256': args.features_sha256, 'factor_formulas': digest(Path(__file__)),
               'outputs': {}, 'model_fits': 0, 'live_trading_enabled': False}
    for factor in NAMES:
        ranks = native_scores(panel, factor, 'preregistered-static-v1-' + args.features_sha256[:12])
        path = args.output / (factor + '.csv')
        ranks.to_csv(path, index=False, float_format='%.17g')
        receipt['outputs'][factor] = {'sha256': digest(path), 'rows': len(ranks),
                                      'signal_dates': ranks['signal_date'].nunique()}
    (args.output / 'scores-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
