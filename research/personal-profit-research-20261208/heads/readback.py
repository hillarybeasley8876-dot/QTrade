"""Read back the original head, independently check old evidence and split the holding phases."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose import BASE, ETF, INITIAL, QUARTERLY, gross_ratio, verify


def verify_heads(archive, daily, older):
    head = pd.read_parquet(archive)
    assert len(head) == 8_800 and len(head['entry_session'].unique()) == 440
    assert not head.duplicated(['entry_session', 'rank']).any()
    assert head.groupby('entry_session')['rank'].apply(lambda rank: rank.tolist() == list(range(1, 21))).all()
    assert head.loc[head['is_review'], 'eligible_rank'].eq(head.loc[head['is_review'], 'rank']).all()
    assert head.loc[~head['is_review'], 'eligible_rank'].isna().all()
    assert not head.loc[~head['h5_mature'], 'h5_exit_raw_open'].notna().any()
    assert not head.loc[~head['h10_mature'], 'h10_exit_raw_open'].notna().any()
    assert not head.loc[~head['h20_mature'], 'h20_exit_raw_open'].notna().any()
    review = head.loc[head['is_review'] & head['risk_accepts_new'] & head['rank'].le(3)]
    prior = pd.read_csv(older).rename(columns={'session': 'entry_session', 'rank': 'prior_rank'})
    prior = prior.loc[prior['risk_accepts_new'] & prior['prior_rank'].le(3)]
    combined = review.merge(prior, on=['entry_session', 'instrument'], how='outer',
                            suffixes=('', '_prior'), indicator=True, validate='one_to_one')
    assert combined['_merge'].eq('both').all() and combined['rank'].eq(combined['prior_rank']).all()
    matches, cross_year = {}, {}
    for horizon in (5, 10):
        name = f'h{horizon}'
        present = combined[f'{name}_gross_prior'].notna()
        compare = combined.loc[present, [f'{name}_gross', f'{name}_gross_prior']]
        matches[name] = int(present.sum())
        assert np.allclose(compare.iloc[:, 0], compare.iloc[:, 1], rtol=0, atol=1e-12)
        extended = combined.loc[~present & combined[f'{name}_gross'].notna()]
        assert extended[f'{name}_status'].eq('OUTSIDE_REPORT_WINDOW').all()
        cross_year[name] = sorted(extended['entry_session'].unique().tolist())
    assert pd.read_csv(daily).query('group == "top3"')['entry_session'].nunique() == 440
    return head, {'heads': len(head), 'score_dates': head['entry_session'].nunique(),
                  'review_dates': head.loc[head['is_review'], 'entry_session'].nunique(),
                  'risk_allowed_review_dates': review['entry_session'].nunique(),
                  'review_top3_with_prior_same_window': matches, 'cross_year_extension_only': cross_year}


def phases(head):
    etf = pd.read_parquet(ETF)['open']
    etf.index = etf.index.strftime('%Y-%m-%d')
    phases = [('h1to5', 'entry_session', 'h5_exit_session', 'entry_hfq_open', 'h5_exit_hfq_open'),
              ('h6to10', 'h5_exit_session', 'h10_exit_session', 'h5_exit_hfq_open', 'h10_exit_hfq_open'),
              ('h11to20', 'h10_exit_session', 'h20_exit_session', 'h10_exit_hfq_open', 'h20_exit_hfq_open')]
    top = head.loc[head['rank'].le(5)].copy()
    columns = ['entry_session', 'signal_session', 'fold', 'instrument', 'rank', 'is_review', 'risk_accepts_new']
    pieces = []
    common = top[['h5_gross', 'h10_gross', 'h20_gross']].notna().all(axis=1)
    for phase, start, end, open_start, open_end in phases:
        data = top[columns].copy()
        data['phase'] = phase
        data['phase_start'] = top[start]
        data['phase_end'] = top[end]
        data['phase_gross'] = gross_ratio(top[open_end], top[open_start]).where(common)
        data['phase_etf'] = gross_ratio(top[end].map(etf), top[start].map(etf)).where(common)
        data['phase_vs_etf'] = data['phase_gross'] - data['phase_etf']
        pieces.append(data)
    return pd.concat(pieces, ignore_index=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    path = args.results
    quarterly = path/'quarterly-top20.parquet'
    daily = path/'quarterly-daily.csv'
    older = BASE/'personal-p4-return-diagnostic-20261119-v1/review-candidates.csv'
    head, receipt = verify_heads(quarterly, daily, older)
    phase_details = path/'quarterly-phase-details.csv'
    phases(head).to_csv(phase_details, index=False)
    original = pd.read_csv(path/'initial-summary.csv')
    initial = original.query('sampling == "all" and group == "top5" and horizon == 5 and period in ["2025", "2026"]')
    receipt['initial_h5_rank_ic'] = initial.query('metric == "rank_ic"').set_index('period')['mean'].to_dict()
    assert abs(receipt['initial_h5_rank_ic']['2025'] - .05510) < .00001
    assert abs(receipt['initial_h5_rank_ic']['2026'] - .06892) < .00001
    initial_daily = pd.read_csv(path/'initial-daily.csv').query('group == "top5" and horizon == 5')
    receipt['initial_h5_top5_gross'] = initial_daily.groupby(initial_daily['observation_day'].str[:4])['gross'].mean().to_dict()
    assert abs(receipt['initial_h5_top5_gross']['2025'] - .007161) < .000001
    assert abs(receipt['initial_h5_top5_gross']['2026'] - (-.004689)) < .000001
    receipt['source_sha256'] = {str(p): verify(p) for p in [QUARTERLY, INITIAL, quarterly, daily, older, phase_details]}
    (path/'readback.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
