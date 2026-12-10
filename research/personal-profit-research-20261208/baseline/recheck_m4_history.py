"""Read the frozen inputs and rerun the original M4 scoring without fitting."""

from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import warnings

import lightgbm
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import qlib
from qlib.data.dataset.processor import Fillna, ZScoreNorm


MOUNT = Path(os.environ.get("QTRADE_DATA_ROOT", Path.home() / "QTrade-data"))
RECOVERY = MOUNT / 'personal-30k-p3-recovery-20261116-v1'
QUARTERLY = RECOVERY / 'portfolio/quarterly-v1'
NATIVE = RECOVERY / 'portfolio/final-ma60-v2/paths/ma60'
FEATURES = MOUNT / 'personal-30k-p3-20261115-v1/models/features'
NATIVE_DOCS = ('decisions', 'contract', 'valuation-audit', 'source-control-audit')


def require(condition, context):
    if not condition:
        raise ValueError(context)


def pin(path, expected=None):
    with path.open('rb') as source:
        observed = file_digest(source, 'sha256').hexdigest()
    require(expected is None or observed == expected, (str(path), 'SOURCE_DIGEST'))
    return observed


def object_pin(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                             allow_nan=False).encode()).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    require(expected is None or sha256(raw).hexdigest() == expected, (str(path), 'JSON_DIGEST'))
    return json.loads(raw)


def build_fold_checklist(merge, feature_id):
    files = {}
    runtimes = {}
    for fold in merge['folds']:
        name = fold['fold']['id']
        model_root = QUARTERLY / 'models' / f'M4-{name}'
        result = read(model_root / 'result.json', fold['result_sha256'])
        require(result['fold'] == fold['fold'] and result['training_id'] == fold['training_id'] and
                result['label']['expression'] == 'HFQ_OPEN(t+6)/HFQ_OPEN(t+1)-1' and
                result['last_fit_label_endpoint'] == fold['last_fit_label_endpoint'] and
                result['historical_input_arrival_clocks'] == 'UNKNOWN' and
                result['feature_preparation_id'] == feature_id and result['live_trading_enabled'] is False,
                (name, 'TRAINING_IDENTITY_BINDING'))
        artifact_root = model_root / 'model'
        recipe = read(artifact_root / 'processor-recipe.json')
        require(recipe['receipt_id'] == result['processor_id'] and
                object_pin({k: v for k, v in recipe.items() if k != 'receipt_id'}) == recipe['receipt_id'] and
                recipe['feature_order'] == result['feature_order'] and
                recipe['fit_index_sha256'] == result['fit_index_sha256'] and
                recipe['recipe']['normalizer'] == 'ZScoreNorm', (name, 'PROCESSOR_BINDING'))
        model_path = artifact_root / 'model.txt'
        state_path = artifact_root / 'processor-state.npz'
        state_pin = pin(state_path, recipe['state_sha256'])
        model_pin = pin(model_path)
        names = result['feature_order']
        train_start, train_end = result['fold']['segments']['train']
        native_normalizer = ZScoreNorm(fit_start_time=train_start, fit_end_time=train_end, fields_group='feature')
        with np.load(state_path, allow_pickle=False) as state:
            native_normalizer.mean_train, native_normalizer.std_train, native_normalizer.ignore = (
                state['mean'], state['scale'], state['ignore'])
        native_normalizer.cols = pd.MultiIndex.from_product([['feature'], names])
        model = lightgbm.Booster(model_file=str(model_path))
        require(model.num_feature() == len(names) == 158, (name, 'ALPHA158_FEATURE_COUNT'))
        runtimes[name] = (native_normalizer, model, names)
        files[name] = {'training_id': result['training_id'], 'training_result_sha256': fold['result_sha256'],
                       'processor_id': result['processor_id'], 'processor_state_sha256': state_pin,
                       'processor_recipe_sha256': pin(artifact_root / 'processor-recipe.json'),
                       'model_sha256': model_pin, 'label_id': result['label']['id'],
                       'last_fit_label_endpoint': result['last_fit_label_endpoint']}
    return files, runtimes


def verify_scores(path, expected, fold_by_signal, runtimes):
    fill = Fillna(fields_group='feature', fill_value=0)
    verified_rows = Counter()
    file = pq.ParquetFile(path)
    for batch in file.iter_batches(batch_size=8192, use_threads=False):
        frame = batch.to_pandas()
        timestamps = frame.index.get_level_values('datetime')
        source_folds = timestamps.map(fold_by_signal)
        for name in source_folds.dropna().unique():
            normalizer, model, names = runtimes[name]
            raw = frame.loc[source_folds == name, names]
            require(raw.index.isin(expected.index).all(), (name, 'SCORE_MEMBERSHIP'))
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='Setting an item of incompatible dtype',
                                        category=FutureWarning, module='qlib.data.dataset.processor')
                normalized = normalizer(pd.concat({'feature': raw.copy()}, axis=1))
            normalized = fill(normalized)['feature']
            scores = model.predict(normalized.to_numpy(), num_threads=2)
            reference = expected.loc[raw.index, 'score'].to_numpy()
            require(np.array_equal(scores, reference),
                    (name, 'FROZEN_SCORE_CHANGED', float(np.max(np.abs(scores - reference)))))
            verified_rows[name] += len(reference)
    require(sum(verified_rows.values()) == len(expected), 'SCORE_READBACK_COUNT')
    return dict(verified_rows)


def audit():
    require(qlib.__version__ == '0.9.7' and lightgbm.__version__ == '4.6.0', 'FROZEN_RUNTIME_VERSION')
    acceptance = read(NATIVE / 'acceptance.json')
    request = read(NATIVE / 'request.json')
    require(acceptance['live_trading_enabled'] is acceptance['broker_orders_enabled'] is False and
            acceptance['model_id'] == request['model_id'] == 'M4' and acceptance['state'] == 'COMPLETED',
            'EXPECTED_PINNED_M4_NATIVE_RESULT')
    artifact_pins = acceptance['policies']['S1']['recorder']['artifact_sha256']
    docs = {name: read(NATIVE / f'S1/{name}.json', artifact_pins[f'{name}.json']) for name in NATIVE_DOCS}
    prep_root = Path(request['preparation_root'])
    prep_path = prep_root / 'market-preparation.json'
    preparation = read(prep_path, request['preparation_sha256'])
    require(docs['source-control-audit']['source_controls_id'] == preparation['source_controls_id'],
            'NATIVE_MARKET_SOURCE_IDENTITY')
    decisions = docs['decisions']['decisions']
    sessions = request['execution_sessions']
    require([row['session'] for row in decisions] == sessions and len(sessions) == 440, 'NATIVE_CALENDAR')
    source_audit = docs['source-control-audit']['sessions']
    valuation_audit = docs['valuation-audit']['days']
    require(all([row['session'] for row in rows] == sessions for rows in (source_audit, valuation_audit)),
            'SOURCE_AND_VALUATION_CALENDAR')
    raw_market_path = Path(request['market_closes_path'])
    market_pin = pin(raw_market_path, request['market_closes_sha256'])
    market = pd.read_parquet(raw_market_path)['close']
    model_id = request['model_id']
    merged = QUARTERLY / f'merged/{model_id}'
    merge = read(merged / 'result.json')
    scores_path = merged / 'predictions.parquet'
    scores_pin = pin(scores_path, request['prediction_sha256'])
    require(scores_pin == merge['predictions_sha256'] == acceptance['prediction_sha256'], 'NATIVE_SCORE_ID')
    expected = pd.read_parquet(scores_path)
    require(len(expected) == merge['prediction_rows'] == 1076716 and expected.index.is_unique and
            np.isfinite(expected['score'].to_numpy()).all(), 'SCORE_TABLE')
    folds = {row['fold']['id']: row for row in merge['folds']}
    fold_by_signal = {}
    for row in decisions:
        fold_by_signal[pd.Timestamp(row['signal_session'])] = str(pd.Period(row['session'], freq='Q'))
    require(sorted(fold_by_signal) == sorted(expected.index.get_level_values('datetime').unique()),
            'SCORE_CALENDAR')

    feat_manifest = read(FEATURES / 'features.json')
    alpha_path = FEATURES / 'alpha158.parquet'
    label_path = FEATURES / 'labels.parquet'
    alpha_pin = pin(alpha_path, feat_manifest['files']['alpha158.parquet'])
    label_pin = pin(label_path, feat_manifest['files']['labels.parquet'])
    labels = pd.read_parquet(label_path)
    require(labels.index.is_unique and expected.index.isin(labels.index).all(), 'LABEL_SCORE_ALIGNMENT')
    files, runtimes = build_fold_checklist(merge, feat_manifest['feature_preparation_id'])
    verified = verify_scores(alpha_path, expected, fold_by_signal, runtimes)

    calendar = preparation['calendar']
    offsets = {session: idx for idx, session in enumerate(calendar)}
    session_rows = []
    for row, source, valuation in zip(decisions, source_audit, valuation_audit, strict=True):
        day = row['session']
        signal = row['signal_session']
        stamp = pd.Timestamp(signal)
        fold = fold_by_signal[stamp]
        fold_window = folds[fold]
        require(fold_window['first_signal_session'] <= signal <= fold_window['last_signal_session'] and
                fold_window['first_execution_session'] <= day <= fold_window['last_execution_session'],
                (signal, day, 'FOLD_SESSION_BINDING'))
        require(offsets[signal] + 1 == offsets[day], (day, 'DECISION_NOT_PRIOR_MARKET_SESSION'))
        score_rows = expected.xs(stamp, level='datetime')
        ordering = sorted(zip(score_rows.index, score_rows['score']), key=lambda p: (-p[1], p[0]))
        observed_ranking = row['regulatory_ranked_mainboard_candidates']
        excluded = {item['instrument'] for item in row['exclusions'] if
                    item.get('reason') in {'MAINBOARD_ASOF_PERMISSION', 'REGULATORY_RISK_NEW_BUY',
                                           'FINAL_CASH_CANCELLED_SECURITY', 'THEME_ASOF_UNKNOWN'}}
        reconstructed = [symbol for symbol in observed_ranking if symbol not in excluded]
        if observed_ranking:
            ranked_names = set(observed_ranking)
            require([sym for sym, _ in ordering if sym in ranked_names] == observed_ranking and
                    sorted(reconstructed[:3]) == row['score_selected_before_affordability'],
                    (day, 'ARCHIVED_RANKING_CHANGED'))
        market_window = market.loc[:stamp].tail(60)
        require(len(market_window) == 60 and market_window.index[-1] == stamp, (day, 'MARKET_MA60_WINDOW'))
        ma60 = float(market_window.mean())
        raw_close = float(market_window.iloc[-1])
        if 'target_entry_exposure' in row:
            require(float(row['target_entry_exposure']) == (0.5 if raw_close >= ma60 else 0.25),
                    (day, 'MA60_TARGET'))
        expected_h5 = calendar[offsets[signal] + 6] if offsets[signal] + 6 < len(calendar) else None
        label_rows = labels.loc[(stamp, slice(None)), :].droplevel('datetime').reindex(score_rows.index)
        observed_h5 = label_rows['label_endpoint'].dropna()
        require(observed_h5.empty or (expected_h5 is not None and
                                     (observed_h5 == pd.Timestamp(expected_h5)).all()),
                (day, 'H5_MATURITY_CLOCK'))
        valid_labels = label_rows['raw_label'].notna() & label_rows['label_endpoint'].notna()
        session_rows.append({
            'session': day, 'signal_session': signal, 'fold': fold, 'training_id': files[fold]['training_id'],
            'model_sha256': files[fold]['model_sha256'], 'processor_id': files[fold]['processor_id'],
            'processor_state_sha256': files[fold]['processor_state_sha256'],
            'source_controls_id': preparation['source_controls_id'], 'preparation_sha256': request['preparation_sha256'],
            'source_audit_row_sha256': object_pin(source), 'valuation_audit_row_sha256': object_pin(valuation),
            'decision_row_sha256': object_pin(row), 'score_count': len(ordering),
            'score_slice_sha256': object_pin([(sym, v.hex()) for sym, v in ordering]),
            'raw_score_top20': [sym for sym, _ in ordering[:20]],
            'archived_ranked_mainboard_count': len(observed_ranking),
            'archived_rule_eligible_top20': reconstructed[:20] if observed_ranking else None,
            'native_selected_before_affordability': row.get('score_selected_before_affordability'),
            'rank_evidence': 'NATIVE_REVIEW' if observed_ranking else 'NO_NATIVE_REVIEW_RANK',
            'review': row['rebalance'], 'risk_permits_new': row['risk_accepts_new'],
            'market_close_raw_cny': raw_close, 'ma60_raw_cny': ma60,
            'ma60_input_slice_sha256': object_pin([(str(t.date()), float(v).hex()) for t, v in market_window.items()]),
            'market_target_entry_exposure': row.get('target_entry_exposure'),
            'h5_nominal_observed_calendar_endpoint': expected_h5, 'nonmissing_h5_labels': int(valid_labels.sum()),
            'missing_h5_labels': int((~valid_labels).sum()), 'historical_input_arrival_clock': 'UNKNOWN',
        })
    summary = acceptance['policies']['S1']['summary']
    return {'state': 'FROZEN_M4_MODEL_AND_NATIVE_ACCOUNT_BOUND', 'mode': 'READ_ONLY_OBSERVED_HISTORY',
            'runtime': {'qlib': qlib.__version__, 'lightgbm': lightgbm.__version__, 'pandas': pd.__version__},
            'new_fits': 0, 'account_paths_started': 0, 'score_rows_reproduced_exactly': sum(verified.values()),
            'by_fold_score_rows': verified, 'market_close_sha256': market_pin, 'prediction_sha256': scores_pin,
            'label_sha256': label_pin, 'feature_sha256': alpha_pin, 'fold_models': files,
            'request_sha256': pin(NATIVE / 'request.json'), 'acceptance_sha256': pin(NATIVE / 'acceptance.json'),
            'source_revision': preparation['source_revision'], 'source_root': preparation['source_root'],
            'native_result_id': acceptance['result_id'], 'final_nav_cny': summary['final_nav_cny'],
            'fees_cny': summary['transaction_fees_cny'], 'maximum_drawdown': summary['maximum_drawdown'],
            'daily_bindings': session_rows}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, ensure_ascii=False, allow_nan=False))
