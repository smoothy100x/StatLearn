"""Recover the final export after the original run's NumPy metadata error.

Never repeats CV or changes selected candidates. The original source is archived;
the only runner changes are native-int conversions of tree depth/leaf metadata.
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from compare_course_models import (OUT, ROOT, VotingTreeEnsemble, candidate_specs,
                                    digest, estimator, load_data, metric_record,
                                    render_report, representations, write_json)


def main():
    assert not (OUT / 'results.json').exists()
    started = time.perf_counter()
    plan = json.loads((OUT / 'plan.json').read_text())
    selection = json.loads((OUT / 'selection.json').read_text())
    archived = OUT / 'training_source.py'
    assert digest(archived) == plan['source_hashes']['analysis/compare_course_models.py']
    original = archived.read_text()
    corrected = original.replace("r['tree_depth'] = model.get_depth()", "r['tree_depth'] = int(model.get_depth())")
    corrected = corrected.replace("r['tree_leaves'] = model.get_n_leaves()", "r['tree_leaves'] = int(model.get_n_leaves())")
    assert (ROOT / 'analysis/compare_course_models.py').read_text() == corrected
    assert candidate_specs() == plan['candidates']
    recovery = {'created_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
                'reason': 'All final fits completed, but NumPy int64 tree metadata prevented JSON export.',
                'initial_source_snapshot': 'analysis/course_comparison/training_source.py',
                'initial_source_sha256': digest(archived),
                'corrected_source_sha256': digest(ROOT / 'analysis/compare_course_models.py'),
                'recovery_source_sha256': digest(ROOT / 'analysis/finish_course_export.py'),
                'selection_sha256': digest(OUT / 'selection.json'),
                'only_changes': ['int conversion of tree_depth', 'int conversion of tree_leaves'],
                'cv_repeated': False, 'parameters_changed': False,
                'final_fits_repeated_from_frozen_selection': True}
    write_json(OUT / 'export_recovery.json', recovery)
    data, labels, split = load_data()
    train_ids, test_ids = split['train_ids'], split['test_ids']
    assert train_ids == plan['train_ids'] and test_ids == plan['test_ids']
    X = data.loc[train_ids].to_numpy(dtype=np.float64)
    y = labels.loc[train_ids].to_numpy()
    with threadpool_limits(limits=4):
        arrays, audit = representations(X, data.loc[test_ids].to_numpy(dtype=np.float64), train_ids, test_ids)
        actual = labels.loc[test_ids].to_numpy()
        result = {'created_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
                  'selection_sha256': digest(OUT / 'selection.json'),
                  'plan_sha256': digest(OUT / 'plan.json'), 'classes': plan['classes'],
                  'test_previously_exposed': True, 'test_used_for_selection': False,
                  'n_training': len(train_ids), 'n_test': len(test_ids),
                  'final_preprocessing': audit,
                  'export_recovery_sha256': digest(OUT / 'export_recovery.json'), 'results': []}
        for family, candidate_id in selection['chosen'].items():
            spec = next(c['spec'] for c in selection['candidates'] if c['spec']['id'] == candidate_id)
            model = estimator(spec)
            a, b = arrays[spec['representation']]
            t = time.perf_counter()
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always')
                model.fit(a, y)
                fit_seconds = time.perf_counter() - t
                t = time.perf_counter()
                pred = model.predict(b)
                predict_seconds = time.perf_counter() - t
            r = metric_record(actual, pred, test_ids, plan['classes'])
            r.update({'spec': spec, 'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds,
                      'warnings': sorted({str(w.message) for w in ws})})
            if isinstance(model, VotingTreeEnsemble):
                r['hard_vs_probability_averaging_disagreements'] = int(np.sum(pred != model.forest_.predict(b)))
            if isinstance(model, DecisionTreeClassifier):
                r['tree_depth'] = int(model.get_depth())
                r['tree_leaves'] = int(model.get_n_leaves())
            result['results'].append(r)
                                                                                        
            write_json(OUT / 'test_progress.json', result)
            print(f"TEST {family}: {r['correct']}/161 = {100*r['accuracy']:.2f}%", flush=True)
        result['export_recovery_seconds'] = time.perf_counter() - started
                                                                                    
        result['initial_run_seconds_to_export'] = (
            pd.Timestamp(recovery['created_at_utc']) - pd.Timestamp(plan['created_at_utc'])).total_seconds()
        result['seconds'] = result['initial_run_seconds_to_export'] + result['export_recovery_seconds']
        write_json(OUT / 'results.json', result)
        render_report(result)
        with (OUT / 'report.md').open('a') as f:
            f.write('\nExport recovery: the first run finished all models but could not serialize NumPy integer tree metadata. Only those two metadata casts were corrected. The original source and five-fold results were retained, and final fits were repeated using exactly the frozen selection. See export_recovery.json. The reported total includes time between initial planning and recovery completion.\n')
        print('COURSE_EXPORT_RECOVERED', flush=True)


if __name__ == '__main__':
    main()
