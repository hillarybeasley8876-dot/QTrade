"""Restore the production model on the accepted historical shared snapshots."""

import json
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from export_archived import ACCOUNT, FROZEN_SHA, LEGACY_ACCOUNT, MODEL, PROFILE, ROOT, rank, read, sha

SNAPSHOTS = ROOT / 'personal-30k-p3-20261115-v1/daily/snapshots'
HEAD = '2026-12-07'


def accepted_bundles(profile, head=HEAD):
    sessions = profile['calendar']
    begin = sessions.index('2026-11-16')
    end = sessions.index(head)
    for day, following in zip(sessions[begin:end + 1], sessions[begin + 1:end + 2]):
        source_account = LEGACY_ACCOUNT if day == '2026-11-16' else ACCOUNT
        target_path = source_account / 'targets' / f'{following}.json'
        target = read(target_path) if target_path.is_file() else None
        choices = list((SNAPSHOTS / day).glob('*/bundle.json'))
        if target is not None:
            choices = [path for path in choices if sha(path.with_name('manifest.json')) == target['data_version']]
        assert len(choices) == 1, (day, choices)
        path = choices[0]
        bundle = read(path)
        manifest_path = path.with_name('manifest.json')
        manifest = read(manifest_path)
        assert sha(manifest_path) == bundle['manifest_pin']
        assert manifest['live_trading_enabled'] is False
        assert Path(bundle['root']) == path.parent
        assert bundle['history_sessions'][-1] == manifest['sessions'][-1] == day
        observed = datetime.fromisoformat(bundle['observed_at'])
        before_next_open = observed < datetime.fromisoformat(f'{following}T09:30:00+08:00')
        assert observed >= datetime.fromisoformat(f'{day}T15:00:00+08:00')
        yield day, bundle, manifest, target, before_next_open


def main(output, scratch=None):
    from qtrade.research.daily_top20_paper import score_bundle

    output.mkdir(parents=True, exist_ok=False)
    profile = read(ACCOUNT / 'config.json')
    assert profile['profile_id'] == PROFILE and profile['live_trading_enabled'] is False
    assert sha(MODEL / 'model/frozen.json') == FROZEN_SHA
    model_id = profile['model']['model_id']
    all_scores = []
    for day, bundle, _, target, before_next_open in accepted_bundles(profile):
        if not before_next_open:
            print(f'{day} not scored: source observed after next open', flush=True)
            continue
        kind = 'RESEARCH_RESTORED_SHARED_CLOSE'
        if target and target['action'] == 'TOPK_DROPOUT':
            assert target['score_session'] == day
            source_account = LEGACY_ACCOUNT if day == '2026-11-16' else ACCOUNT
            frame = pd.read_parquet(source_account / 'signals' / target['execution_at'][:10] / 'scores.parquet').reset_index()
            values = dict(target['scores'])
            assert len(frame) == len(values)
            assert all(float(values[row.instrument]) == row.score for row in frame.itertuples())
            kind = 'PROSPECTIVE_PAPER_FROZEN'
        else:
            with TemporaryDirectory(dir=scratch or output, prefix=f'provider-{day}-') as temporary:
                score_bundle(profile, bundle, Path(temporary))
                frame = pd.read_parquet(Path(temporary) / 'scores.parquet').reset_index()
        assert frame['datetime'].dt.strftime('%Y-%m-%d').eq(day).all()
        ranked = rank(frame, model_id, kind, limit=len(profile['universe']))
        ranked.to_parquet(output / f'{day}.parquet', index=False)
        all_scores.append(ranked)
        receipt = {
            'signal_date': day, 'observed_at': bundle['observed_at'], 'source_kind': kind,
            'manifest_sha256': bundle['manifest_pin'], 'accepted_bundle': bundle['root'],
            'score_rows': len(ranked), 'score_sha256': sha(output / f'{day}.parquet'),
            'live_trading_enabled': False,
        }
        (output / f'{day}.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        print(json.dumps(receipt, sort_keys=True), flush=True)
    full = pd.concat(all_scores, ignore_index=True)
    full.to_parquet(output / 'continued_full_mainboard.parquet', index=False)
    full.loc[full['rank'].le(20)].to_csv(output / 'continued_candidates.csv', index=False, float_format='%.17g')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
