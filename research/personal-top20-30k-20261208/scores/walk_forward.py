"""Train disjoint quarterly native9/LightGBM scoring folds on the pinned inputs."""

import json
import sys
from pathlib import Path

import pandas as pd

from export_archived import ACCOUNT, FROZEN_SHA, MODEL, RESULT_SHA, ROOT, rank, read, sha, symbol
from qtrade.research import combinatorial_execution, library_models
from qtrade.research.qlib_core import components, processor_registry, runner
from qlib.workflow import R


SOURCE = MODEL.parents[1] / 'source'


def main(plan_path, output):
    output.mkdir(parents=True, exist_ok=False)
    plan = read(plan_path)
    (output / 'walk_plan.json').write_bytes(plan_path.read_bytes())
    assert plan['live_trading_enabled'] is False
    assert sha(MODEL / 'result.json') == RESULT_SHA and sha(MODEL / 'model/frozen.json') == FROZEN_SHA
    result = read(MODEL / 'result.json')
    identity = read(MODEL / 'model/frozen.json')['identity']
    adapter = components.model('lightgbm').adapter
    configuration = {**adapter.configuration(), 'label': identity['configuration']['label']}
    assert configuration == identity['configuration']
    assert adapter.runtime() == identity['runtime']
    assert processor_registry.descriptor(identity['processor']['id']) == identity['processor']
    source_pins = {}
    for module in (combinatorial_execution, library_models, components, processor_registry):
        path = Path(module.__file__)
        relative = path.relative_to(SOURCE).as_posix()
        pin = sha(path)
        assert pin == identity['source_sha256'][relative], relative
        source_pins[relative] = pin
    files = ['inputs/factors.parquet', 'inputs/eligibility-labels.parquet']
    for name in files:
        assert sha(MODEL / name) == result['files'][name]['sha256']
    factors = pd.read_parquet(MODEL / files[0])
    fields = pd.read_parquet(MODEL / files[1])
    assert factors.index.equals(fields.index)
    bundle = {
        'factors': factors, 'labels': fields['label'], 'label_endpoints': fields['label_endpoint'],
        'score_eligible': fields['score_eligible'], 'train_eligible': fields['train_eligible'],
        'learning_eligible': fields['learning_eligible'],
    }
    calendar = pd.Index(read(ROOT / 'qtrade-unified-daily/versions/2026-11-13/contract.json')['sessions'])
    profile = read(ACCOUNT / 'config.json')
    universe = set(map(symbol, profile['universe']))
    source = 'RESEARCH_WALK_FORWARD'
    train_start = identity['segments']['train'][0]
    provider = Path(read(MODEL / 'spec.json')['preparation_root'])
    runner._initialize(provider, output / 'tracking')
    fold_results = []
    for test_start, test_end in plan['score_ranges']:
        cutoff = calendar[calendar < test_start][-1]
        spec = {
            'factor_ids': identity['factor_ids'], 'processor_recipe_id': identity['processor']['id'],
            'segments': {'train': [train_start, cutoff], 'test': [test_start, test_end]},
        }
        fold = output / test_start
        fold.mkdir()
        views = combinatorial_execution.prepare_views(bundle, spec)
        fit_index = views['fit_frame'].index
        train_end = views['label_endpoints'].loc[fit_index].max().strftime('%Y-%m-%d')
        assert train_end <= cutoff < test_start
        inference, training, norm = processor_registry.native_datasets(views, spec)
        model = adapter.create()
        history = {}
        with R.start(experiment_name='top20_h5_walk_forward', recorder_name=test_start):
            adapter.fit(model, training, history)
        model_path = fold / 'model.txt'
        model.model.save_model(str(model_path))
        model_id = sha(model_path)
        scores = adapter.predict(model, inference, 'test').rename('score').reset_index()
        selected = scores.loc[scores['instrument'].isin(universe)]
        ranked = rank(selected.copy(), model_id, source)
        full_ranked = rank(scores.copy(), model_id, source)
        ranked.to_csv(fold / 'mainboard.csv', index=False, float_format='%.17g')
        full_ranked.to_csv(fold / 'full.csv', index=False, float_format='%.17g')
        scores.to_parquet(fold / 'scores.parquet', index=False)
        receipt = {
            'planned_score_start': test_start, 'planned_score_end': test_end,
            'training_start': train_start, 'training_cutoff': cutoff,
            'fit_last_decision': fit_index.get_level_values('datetime').max().strftime('%Y-%m-%d'),
            'train_label_endpoint_max': train_end, 'fit_index_sha256': views['fit_index_sha256'],
            'fit_rows': len(fit_index), 'full_score_rows': len(scores), 'mainboard_score_rows': len(selected),
            'score_dates': ranked['signal_date'].nunique(), 'actual_score_start': ranked['signal_date'].min(),
            'actual_score_end': ranked['signal_date'].max(), 'model_sha256': model_id,
            'scores_sha256': sha(fold / 'scores.parquet'),
            'mainboard_csv_sha256': sha(fold / 'mainboard.csv'), 'full_csv_sha256': sha(fold / 'full.csv'),
            'cohort': 'DEVELOPMENT' if test_start < plan['time_holdout'][0] else 'TIME_HOLDOUT',
        }
        (fold / 'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        fold_results.append(receipt)
        print(json.dumps(receipt, sort_keys=True), flush=True)
        del views, inference, training, norm, model, scores, selected, ranked, full_ranked
    for scope in ('mainboard', 'full'):
        rows = pd.concat([pd.read_csv(output / row['planned_score_start'] / f'{scope}.csv', float_precision='round_trip')
                          for row in fold_results], ignore_index=True)
        assert not rows.duplicated(['signal_date', 'rank']).any()
        rows.to_csv(output / f'walk_{scope}.csv', index=False, float_format='%.17g')
    receipt = {
        'live_trading_enabled': False, 'walk_plan_sha256': sha(plan_path), 'inputs': {name: result['files'][name] for name in files},
        'source_files_sha256': source_pins, 'folds': fold_results, 'mainboard_sha256': sha(output / 'walk_mainboard.csv'),
        'full_sha256': sha(output / 'walk_full.csv'), 'configuration': configuration,
        'runtime': adapter.runtime(),
    }
    (output / 'walk_receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
