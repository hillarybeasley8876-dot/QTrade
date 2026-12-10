"""Bind complete date-level score inputs for independent replay."""

import json
import sys
from pathlib import Path

import pandas as pd

from export_archived import ACCOUNT, rank, read, sha, symbol


def assemble_walk(root):
    walk = root / 'walk-v3'
    receipt = read(walk / 'walk_receipt.json')
    assert receipt['live_trading_enabled'] is False
    universe = set(map(symbol, read(ACCOUNT / 'config.json')['universe']))
    parts = []
    source = 'RESEARCH_WALK_FORWARD'
    for fold in receipt['folds']:
        path = walk / fold['planned_score_start'] / 'scores.parquet'
        assert sha(path) == fold['scores_sha256']
        scores = pd.read_parquet(path)
        selected = scores.loc[scores['instrument'].isin(universe)]
        assert len(selected) == fold['mainboard_score_rows']
        parts.append(rank(selected.copy(), fold['model_sha256'], source, limit=len(universe)))
    return pd.concat(parts, ignore_index=True), sha(walk / 'walk_receipt.json')


def main(root, output, continuation):
    output.mkdir(parents=True, exist_ok=False)
    archive = root / 'archive-v2'
    frozen_path = archive / 'archived_full_mainboard.parquet'
    archived = read(archive / 'archived_receipt.json')
    assert sha(frozen_path) == archived['full_mainboard_sha256']
    frozen = pd.read_parquet(frozen_path)
    continuation_pin = None
    if continuation:
        continued_path = root / continuation / 'continued_full_mainboard.parquet'
        continuation_pin = sha(continued_path)
        added = pd.read_parquet(continued_path)
        overlap = set(added['signal_date']) & set(frozen['signal_date'])
        pd.testing.assert_frame_equal(frozen.loc[frozen['signal_date'].isin(overlap)].reset_index(drop=True),
                                      added.loc[added['signal_date'].isin(overlap)].reset_index(drop=True))
        frozen = pd.concat([frozen.loc[~frozen['signal_date'].isin(overlap)], added], ignore_index=True)
    walk, walk_sha = assemble_walk(root)
    assert not set(walk['signal_date']) & set(frozen['signal_date'])
    full = pd.concat([walk, frozen], ignore_index=True).sort_values(['signal_date', 'rank'])
    assert not full.duplicated(['signal_date', 'rank']).any()
    assert full.groupby('signal_date')['rank'].cumcount().add(1).eq(full['rank']).all()
    full.to_parquet(output / 'full_mainboard.parquet', index=False)
    full.loc[full['rank'].le(20)].to_csv(output / 'candidates.csv', index=False, float_format='%.17g')
    receipt = {
        'live_trading_enabled': False, 'source_walk_receipt_sha256': walk_sha,
        'source_archive_receipt_sha256': sha(archive / 'archived_receipt.json'),
        'source_continued_parquet_sha256': continuation_pin,
        'files': {name: sha(output / name) for name in ('full_mainboard.parquet', 'candidates.csv')},
        'first_signal': full['signal_date'].min(), 'last_signal': full['signal_date'].max(),
        'rows': len(full), 'signal_dates_by_source': full.groupby('score_source')['signal_date'].nunique().to_dict(),
    }
    (output / 'score_panel_receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
