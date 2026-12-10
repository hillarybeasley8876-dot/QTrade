"""Project the pinned production-model score archives into replay inputs."""

import hashlib
import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data"))
TRUSTED = ROOT / 'trusted-alpha-research-20261104'
MODEL = TRUSTED / 'p07-top20-paper-20261116-v2/model-research/run'
ACCOUNT = TRUSTED / 'p08-top20-paper-preopen-20261123-v1/account'
LEGACY_ACCOUNT = TRUSTED / 'p07-top20-paper-lineage-20261116-v1/account'
RESULT_SHA = '54c35996304222d28afa2acdbc710f8363b4fe617e6db73d5231b81e5209ab58'
FROZEN_SHA = '37a1f97de088dd0d5338a89c57a8a3dde8d3910381ff1011568a4fe494eccc58'
PROFILE = '996e8d31226cd40eefd0fc01e11589c8b370ae70c5ad1ed4900633a52157fe51'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def symbol(code):
    return code.replace('.', '').upper()


def rank(frame, model_id, score_source, limit=20):
    frame = frame.rename(columns={'datetime': 'signal_date', 'instrument': 'symbol'})
    frame['signal_date'] = pd.to_datetime(frame['signal_date']).dt.strftime('%Y-%m-%d')
    assert not frame.duplicated(['signal_date', 'symbol']).any()
    assert np.isfinite(frame['score']).all()
    frame = frame.sort_values(['signal_date', 'score', 'symbol'], ascending=[True, False, True])
    frame['rank'] = frame.groupby('signal_date').cumcount() + 1
    frame['model_id'] = model_id
    frame['score_source'] = score_source
    return frame.loc[frame['rank'].le(limit), ['signal_date', 'symbol', 'rank', 'score', 'model_id', 'score_source']]


def main(output):
    assert sha(MODEL / 'result.json') == RESULT_SHA
    assert sha(MODEL / 'model/frozen.json') == FROZEN_SHA
    result = read(MODEL / 'result.json')
    assert result['live_trading_enabled'] is False
    profile = read(ACCOUNT / 'config.json')
    assert profile['profile_id'] == PROFILE
    assert profile['live_trading_enabled'] is False
    assert profile['broker_orders_enabled'] is False
    model_id = profile['model']['model_id']
    identity = profile['model']['identity']
    assert identity == read(MODEL / 'model/frozen.json')['identity']
    model_scores = MODEL / 'scores.parquet'
    model_scores_sha = sha(model_scores)
    assert model_scores_sha == result['files']['scores.parquet']['sha256']
    raw_scores = pd.read_parquet(model_scores).reset_index()
    universe = set(map(symbol, profile['universe']))
    observations = {}
    ranked = {}
    all_mainboard = []
    for segment in ('valid', 'test'):
        start, end = identity['segments'][segment]
        data = raw_scores.loc[raw_scores['datetime'].between(start, end)].copy()
        for scope, eligible in [('full', data), ('mainboard', data.loc[data['instrument'].isin(universe)])]:
            name = f'archived_{segment}_{scope}'
            ranked[name] = rank(eligible.copy(), model_id, f'ARCHIVED_FROZEN_{segment.upper()}')
            observations[name] = {'score_rows': len(eligible), 'dates': ranked[name]['signal_date'].nunique()}
            if segment == 'test' and scope == 'mainboard':
                all_mainboard.append(rank(eligible.copy(), model_id, 'ARCHIVED_FROZEN_TEST', limit=len(universe)))
    actual = []
    legacy_config = read(LEGACY_ACCOUNT / 'config.json')
    assert legacy_config['model']['model_id'] == model_id
    assert legacy_config['live_trading_enabled'] is False
    assert legacy_config['universe'] == profile['universe']
    for path in sorted([*(LEGACY_ACCOUNT / 'targets').glob('*.json'), *(ACCOUNT / 'targets').glob('*.json')]):
        target = read(path)
        if target['action'] != 'TOPK_DROPOUT':
            continue
        frozen_path = path.parents[1] / 'signals' / path.stem / 'scores.parquet'
        meta = read(frozen_path.with_name('feature-source.json'))
        assert meta['score_session'] == target['score_session']
        assert meta['forward_manifest_sha256'] == target['data_version']
        frame = pd.read_parquet(frozen_path).reset_index()
        assert frame['datetime'].dt.strftime('%Y-%m-%d').eq(target['score_session']).all()
        target_map = dict(target['scores'])
        assert len(target_map) == len(frame)
        assert all(float(target_map[row.instrument]) == row.score for row in frame.itertuples())
        actual.append(rank(frame, model_id, 'PROSPECTIVE_PAPER_FROZEN'))
        all_mainboard.append(rank(frame, model_id, 'PROSPECTIVE_PAPER_FROZEN', limit=len(universe)))
        observations[path.stem] = {
            'score_rows': len(frame), 'signal_date': target['score_session'],
            'generated_at': target['generated_at'], 'execution_at': target['execution_at'],
            'target_sha256': sha(path), 'scores_sha256': sha(frozen_path),
            'manifest_sha256': target['data_version'],
        }
    assert actual
    ranked['paper_prospective'] = pd.concat(actual, ignore_index=True)
    replay = pd.concat([ranked['archived_test_mainboard'], ranked['paper_prospective']], ignore_index=True)
    assert not replay.duplicated(['signal_date', 'rank']).any()
    for name, frame in {**ranked, 'candidates': replay}.items():
        frame.to_csv(output / f'{name}.csv', index=False, float_format='%.17g')
    pd.concat(all_mainboard, ignore_index=True).to_parquet(output / 'archived_full_mainboard.parquet', index=False)
    receipt = {
        'live_trading_enabled': False, 'model_id': model_id, 'model_result_sha256': RESULT_SHA,
        'frozen_sha256': FROZEN_SHA, 'archive_scores_sha256': model_scores_sha,
        'profile_id': PROFILE, 'universe_count': len(universe),
        'model_completed_at': profile['model']['model_completed_at'],
        'segments': identity['segments'], 'configuration': identity['configuration'],
        'observations': observations, 'full_mainboard_sha256': sha(output / 'archived_full_mainboard.parquet'),
    }
    (output / 'archived_receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
