"""Evaluate the original, fixed model roster once on the saved 161-sample holdout."""
import hashlib
import json
import platform
import subprocess
import time
import warnings
from pathlib import Path

from pilot import ROOT, build_candidates
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

OUT = ROOT / 'analysis/holdout'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(value):
    if isinstance(value, BaseEstimator):
        return {'estimator': value.__class__.__name__, 'params': normalize(value.get_params(deep=False))}
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [normalize(v) for v in value]
    if callable(value):
        return value.__module__ + '.' + value.__qualname__
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
                                                                                   
    assert not (OUT / 'results.json').exists(), 'Holdout already evaluated; inspect existing results.'
    split_path = ROOT / 'analysis/split.json'
    pilot_path = ROOT / 'analysis/pilot_results.json'
    split = json.loads(split_path.read_text())
    pilot = json.loads(pilot_path.read_text())
    candidates = build_candidates()
    assert [n for n, _, _ in candidates] == [r['name'] for r in pilot['results']]
    families = {
        'linear_svm_all': lambda n: n.startswith('linear_svm_all_'),
        'linear_svm_gene_panel': lambda n: n.startswith('linear_svm_ANOVA'),
        'regularized_lda': lambda n: n.startswith('regularized_lda_all_'),
        'pca_regularized_lda': lambda n: n.startswith('PCA'),
        'random_forest': lambda n: n.startswith('random_forest_'),
        'elastic_net_logistic': lambda n: n.startswith('elastic_net_logistic_'),
    }
                                                                          
    cv_choices = {}
    for family, predicate in families.items():
        options = [r for r in pilot['results'] if predicate(r['name'])]
        cv_choices[family] = max(options, key=lambda r: (r['mean_macro_f1'], r['mean_accuracy']))['name']
    manifest = {'created_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
                'n_training': len(split['train_ids']), 'n_test': len(split['test_ids']),
                'split_sha256': digest(split_path), 'pilot_results_sha256': digest(pilot_path),
                'data_sha256': digest(ROOT / 'TCGA-PANCAN-HiSeq/data.csv'),
                'labels_sha256': digest(ROOT / 'TCGA-PANCAN-HiSeq/labels.csv'),
                'cv_selection_rule': 'Highest training-CV macro-F1, then accuracy; ties use original roster order.',
                'cv_chosen_before_testing': cv_choices,
                'candidates': [{'name': n, 'source': s, 'configuration': normalize(m)} for n, s, m in candidates],
                'test_retuning': False}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))

    data = pd.read_csv(ROOT / 'TCGA-PANCAN-HiSeq/data.csv', index_col=0)
    labels = pd.read_csv(ROOT / 'TCGA-PANCAN-HiSeq/labels.csv', index_col=0)
    train_ids, test_ids = split['train_ids'], split['test_ids']
    assert not set(train_ids).intersection(test_ids)
    assert set(train_ids).union(test_ids) == set(data.index) == set(labels.index)
    assert data.index.is_unique and labels.index.is_unique
    X_train = data.loc[train_ids].to_numpy(dtype=np.float64)
    X_test = data.loc[test_ids].to_numpy(dtype=np.float64)
    y_train = labels.loc[train_ids, 'Class'].to_numpy()
    y_test = labels.loc[test_ids, 'Class'].to_numpy()
    classes = sorted(np.unique(y_train).tolist())
    smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
    results = {'design': 'Fixed original 17 configurations refit on all 640 training samples and evaluated on the saved 161 test samples. No test-based tuning.',
               'created_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
               'test_evaluated': True, 'n_training': len(y_train), 'n_test': len(y_test),
               'test_counts': pd.Series(y_test).value_counts().sort_index().to_dict(),
               'classes': classes, 'cv_chosen_before_testing': cv_choices,
               'environment': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                               'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(),
                               'nvidia_smi_exit': smi.returncode, 'device_used': 'CPU', 'threads': 4},
               'results': []}
                                                                                
    with threadpool_limits(limits=4):
        for name, source, model in candidates + [('majority_baseline', 'baseline', DummyClassifier(strategy='most_frequent'))]:
            started = time.monotonic()
            with warnings.catch_warnings(record=True) as caught:
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
            report = classification_report(y_test, pred, labels=classes, output_dict=True, zero_division=0)
            predictions = [{'sample_id': sid, 'actual': actual, 'predicted': predicted}
                           for sid, actual, predicted in zip(test_ids, y_test.tolist(), pred.tolist())]
            record = {'name': name, 'source': source,
                      'cv_selected': name in cv_choices.values(),
                      'accuracy': accuracy_score(y_test, pred),
                      'balanced_accuracy': balanced_accuracy_score(y_test, pred),
                      'macro_f1': f1_score(y_test, pred, average='macro'),
                      'correct': int(np.sum(y_test == pred)), 'incorrect': int(np.sum(y_test != pred)),
                      'classification_report': report,
                      'confusion_matrix': confusion_matrix(y_test, pred, labels=classes).tolist(),
                      'predictions': predictions,
                      'mistakes': [p for p in predictions if p['actual'] != p['predicted']],
                      'seconds': time.monotonic() - started,
                      'warnings': sorted({str(w.message) for w in caught})}
            results['results'].append(record)
            print(f"{name}: {record['correct']}/{len(y_test)} accuracy={100*record['accuracy']:.2f}% macro-F1={record['macro_f1']:.4f} mistakes={record['incorrect']}", flush=True)
    (OUT / 'results.json').write_text(json.dumps(results, indent=2))
    lines = ['# Final holdout comparison', '',
             f"All original configurations were fitted on {len(y_train)} training samples and evaluated on the same {len(y_test)} reserved samples. No settings were changed based on test scores.", '',
             'These samples have now been used for evaluation; further tuning should not treat this split as an unseen test set.', '',
             '| Configuration | Chosen by prior CV | Correct | Test accuracy | Macro-F1 |',
             '|---|---|---:|---:|---:|']
    for r in results['results']:
        lines.append(f"| {r['name']} | {'yes' if r['cv_selected'] else ''} | {r['correct']}/{len(y_test)} | {100*r['accuracy']:.2f}% | {r['macro_f1']:.4f} |")
    lines += ['', '## Test class counts', '', ', '.join(f'{k}: {v}' for k,v in results['test_counts'].items()), '',
              '## Errors by configuration', '']
    for r in results['results']:
        if r['name'] == 'majority_baseline':
            continue
        errors = '; '.join(f"{p['sample_id']}: {p['actual']} -> {p['predicted']}" for p in r['mistakes']) or 'None'
        lines.append(f"- {r['name']}: {errors}")
    lines += ['', '## Interpretation', '',
              'Report the prior CV choices as the primary models. The complete fixed roster is included because the user requested every configuration; do not retune or choose a new configuration by this table.',
              'One test sample changes accuracy by about 0.62 percentage points. Perfect accuracy on this finite split does not imply perfect performance on future cohorts.',
              'Raw predictions, per-class precision/recall/F1, confusion matrices and warnings are stored in results.json. Configurations and input hashes were recorded before scoring in manifest.json.',
              'CUDA is unavailable in this environment; these estimators were evaluated on CPU.', '']
    (OUT / 'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
