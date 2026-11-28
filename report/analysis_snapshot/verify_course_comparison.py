"""Read-only checks of design, predictions, metric arithmetic and references."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from compare_course_models import (GaussianDiscriminant, KernelDensityClassifier,
                                   VotingTreeEnsemble, representations)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/course_comparison'
EXPECTED = ['PCA + ordinary LDA', 'Regularized LDA', 'PCA + QDA',
            'PCA + regularized QDA', 'k-nearest neighbors',
            'Kernel density classifier', 'Classification tree',
            'Bagged classification trees', 'Random forest', 'Majority baseline']


def read(name):
    return json.loads((OUT / name).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_partition(fit_ids, val_ids, train_ids, test_ids):
    assert len(fit_ids) == len(set(fit_ids))
    assert len(val_ids) == len(set(val_ids))
    assert not set(fit_ids) & set(val_ids)
    assert not (set(fit_ids) | set(val_ids)) & set(test_ids)
    assert set(fit_ids) | set(val_ids) == set(train_ids)


def verify_design():
    plan, selection, result = read('plan.json'), read('selection.json'), read('results.json')
    split = json.loads((ROOT / 'analysis/split.json').read_text())
    assert plan['train_ids'] == split['train_ids']
    assert plan['test_ids'] == split['test_ids']
    assert len(plan['train_ids']) == 640 and len(plan['test_ids']) == 161
    assert not set(plan['train_ids']) & set(plan['test_ids'])
    assert plan['families'] == EXPECTED[:-1]
    assert list(selection['chosen']) == EXPECTED
    assert len(plan['candidates']) == len({c['id'] for c in plan['candidates']})
    assert set(c['family'] for c in plan['candidates']) == set(EXPECTED)
    for relative, value in plan['source_hashes'].items():
        if relative == 'analysis/compare_course_models.py' and (OUT / 'export_recovery.json').exists():
            recovery = read('export_recovery.json')
            archive = ROOT / recovery['initial_source_snapshot']
            assert sha(archive) == value == recovery['initial_source_sha256']
            fixed = archive.read_text().replace("r['tree_depth'] = model.get_depth()", "r['tree_depth'] = int(model.get_depth())")
            fixed = fixed.replace("r['tree_leaves'] = model.get_n_leaves()", "r['tree_leaves'] = int(model.get_n_leaves())")
            assert (ROOT / relative).read_text() == fixed
            assert sha(ROOT / relative) == recovery['corrected_source_sha256']
            assert sha(ROOT / 'analysis/finish_course_export.py') == recovery['recovery_source_sha256']
            assert recovery['selection_sha256'] == sha(OUT / 'selection.json')
            assert result['export_recovery_sha256'] == sha(OUT / 'export_recovery.json')
            assert recovery['parameters_changed'] is False and recovery['cv_repeated'] is False
        else:
            assert sha(ROOT / relative) == value, relative
    assert selection['plan_sha256'] == result['plan_sha256'] == sha(OUT / 'plan.json')
    assert result['selection_sha256'] == sha(OUT / 'selection.json')
    assert plan['created_at_utc'] <= selection['created_at_utc'] <= result['created_at_utc']
    for item in [plan, selection, result]:
        assert item['test_previously_exposed'] is True
        assert item['test_used_for_selection'] is False
    assert selection['frozen_before_this_run_test_scoring'] is True
    data = pd.read_csv(ROOT / 'TCGA-PANCAN-HiSeq/data.csv', index_col=0)
    labels = pd.read_csv(ROOT / 'TCGA-PANCAN-HiSeq/labels.csv', index_col=0)['Class']
    assert data.shape == (801, 20531)
    assert all(c.startswith('gene_') for c in data.columns)
    assert np.isfinite(data.to_numpy()).all()
    expected_folds = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(
        np.zeros(640), labels.loc[plan['train_ids']]))
    validation_ids = []
    assert len(selection['preprocessing']) == len(plan['folds']) == 5
    for fold, audit, (fit, val) in zip(plan['folds'], selection['preprocessing'], expected_folds):
        assert_partition(fold['fit_ids'], fold['validation_ids'], plan['train_ids'], plan['test_ids'])
        assert fold['fit_ids'] == [plan['train_ids'][i] for i in fit]
        assert fold['validation_ids'] == [plan['train_ids'][i] for i in val]
        assert audit['fit_ids'] == fold['fit_ids']
        assert audit['evaluate_ids'] == fold['validation_ids']
        x = data.loc[audit['fit_ids']].to_numpy()
        x = x[:, np.ptp(x, axis=0) > 0]
        assert audit['features_retained'] == x.shape[1]
        scaler = StandardScaler().fit(x)
        assert audit['scaler_mean_sha256'] == hashlib.sha256(scaler.mean_.tobytes()).hexdigest()
        assert audit['pca_fit_mean_max_abs'] < 1e-10
        assert len(audit['pca_explained_variance_ratio']) == 100
        validation_ids.extend(fold['validation_ids'])
    assert len(validation_ids) == len(set(validation_ids)) == 640
    assert set(validation_ids) == set(plan['train_ids'])
    audit = result['final_preprocessing']
    assert audit['fit_ids'] == plan['train_ids']
    assert audit['evaluate_ids'] == plan['test_ids']
    x = data.loc[audit['fit_ids']].to_numpy()
    x = x[:, np.ptp(x, axis=0) > 0]
    assert audit['features_retained'] == x.shape[1]
    assert audit['scaler_mean_sha256'] == hashlib.sha256(StandardScaler().fit(x).mean_.tobytes()).hexdigest()
    assert audit['pca_fit_mean_max_abs'] < 1e-10
    for c in plan['candidates']:
        if c['family'] in ['PCA + QDA', 'PCA + regularized QDA']:
            d = int(c['representation'][3:])
            for fold in plan['folds']:
                assert d < labels.loc[fold['fit_ids']].value_counts().min()
    # Positive control: the partition checker must reject a test ID in a fit fold.
    caught = False
    try:
        corrupted = plan['folds'][0]['fit_ids'][:-1] + [plan['test_ids'][0]]
        assert_partition(corrupted, plan['folds'][0]['validation_ids'], plan['train_ids'], plan['test_ids'])
    except AssertionError:
        caught = True
    assert caught, 'Partition corruption went undetected'
    print('COURSE_DESIGN_VERIFIED')


def check_record(record, ids, labels, classes):
    predictions = record['predictions']
    assert [p['sample_id'] for p in predictions] == ids
    actual = labels.loc[ids].to_numpy()
    assert_array_equal([p['actual'] for p in predictions], actual)
    pred = np.asarray([p['predicted'] for p in predictions])
    assert set(pred) <= set(classes)
    assert record['correct'] == int(np.sum(actual == pred))
    assert_allclose(record['accuracy'], accuracy_score(actual, pred), atol=1e-14)
    assert_allclose(record['macro_f1'], f1_score(actual, pred, labels=classes, average='macro'), atol=1e-14)
    assert_allclose(record['balanced_accuracy'], balanced_accuracy_score(actual, pred), atol=1e-14)
    assert_array_equal(record['confusion_matrix'], confusion_matrix(actual, pred, labels=classes))
    report = classification_report(actual, pred, labels=classes, output_dict=True, zero_division=0)
    for key, value in report.items():
        if isinstance(value, dict):
            for metric, score in value.items():
                assert_allclose(record['per_class'][key][metric], score, atol=1e-14)
        else:
            assert_allclose(record['per_class'][key], value, atol=1e-14)
    assert record['mistakes'] == [p for p in predictions if p['actual'] != p['predicted']]


def verify_metrics():
    plan, selection, result = read('plan.json'), read('selection.json'), read('results.json')
    labels = pd.read_csv(ROOT / 'TCGA-PANCAN-HiSeq/labels.csv', index_col=0)['Class']
    assert len(selection['candidates']) == len(plan['candidates'])
    assert [r['spec'] for r in selection['candidates']] == plan['candidates']
    for candidate in selection['candidates']:
        assert len(candidate['folds']) == 5
        for record, fold in zip(candidate['folds'], plan['folds']):
            assert record['fold'] == fold['fold']
            check_record(record, fold['validation_ids'], labels, plan['classes'])
        assert_allclose(candidate['mean_accuracy'], np.mean([f['accuracy'] for f in candidate['folds']]), atol=1e-14)
        assert_allclose(candidate['mean_macro_f1'], np.mean([f['macro_f1'] for f in candidate['folds']]), atol=1e-14)
    for family in EXPECTED:
        choices = [c for c in selection['candidates'] if c['spec']['family'] == family]
        best = max(choices, key=lambda c: (c['mean_macro_f1'], c['mean_accuracy']))
        assert selection['chosen'][family] == best['spec']['id']
    assert [r['spec']['family'] for r in result['results']] == EXPECTED
    for record in result['results']:
        assert selection['chosen'][record['spec']['family']] == record['spec']['id']
        check_record(record, plan['test_ids'], labels, plan['classes'])
    majority = labels.loc[plan['train_ids']].value_counts().idxmax()
    assert all(p['predicted'] == majority for p in result['results'][-1]['predictions'])
    # Positive control: corrupted saved arithmetic must fail the same metric checker.
    bad = copy.deepcopy(result['results'][0])
    bad['accuracy'] = 0.123456
    caught = False
    try:
        check_record(bad, plan['test_ids'], labels, plan['classes'])
    except AssertionError:
        caught = True
    assert caught, 'Metric corruption went undetected'
    print('COURSE_METRICS_VERIFIED')


class MLECovariance:
    def __init__(self, lam=0):
        self.lam = lam

    def fit(self, X, y=None):
        centered = X - X.mean(axis=0)
        self.covariance_ = centered.T @ centered / len(X) + self.lam * np.eye(X.shape[1])
        return self


def verify_references():
    rng = np.random.default_rng(8701)
    y = np.repeat(np.array(['A', 'B', 'C']), [23, 31, 37])
    X = rng.normal(size=(len(y), 7))
    X[y == 'B'] = X[y == 'B'] * 1.6 + 1.2
    X[y == 'C'] = X[y == 'C'] * .7 - .8
    query = rng.normal(size=(19, 7))
    cases = 0
    for lam in [0.0, .1, 10.0]:
        lda = GaussianDiscriminant(pooled=True, lam=lam).fit(X, y)
        reference = LinearDiscriminantAnalysis(solver='lsqr', covariance_estimator=MLECovariance(lam)).fit(X, y)
        # Centering scores removes the common quadratic and log-determinant terms.
        ours = lda.decision_function(query)
        theirs = reference.decision_function(query)
        assert_allclose(ours - ours[:, :1], theirs - theirs[:, :1], atol=1e-10)
        assert_array_equal(lda.predict(query), reference.predict(query))
        qda = GaussianDiscriminant(pooled=False, lam=lam).fit(X, y)
        scores = []
        for c in np.unique(y):
            a = X[y == c]
            scores.append(multivariate_normal.logpdf(query, mean=a.mean(axis=0),
                           cov=np.cov(a, rowvar=False, bias=True) + lam * np.eye(X.shape[1]))
                           + np.log(len(a) / len(X)))
        scores = np.asarray(scores).T
        ours = qda.decision_function(query)
        assert_allclose(ours - ours[:, :1], scores - scores[:, :1], atol=1e-10)
        assert_array_equal(qda.predict(query), np.unique(y)[scores.argmax(axis=1)])
        cases += 2
    for bandwidth in [1.0, 10.0]:
        kde = KernelDensityClassifier(bandwidth).fit(X, y)
        reference = []
        for c in np.unique(y):
            a = X[y == c]
            d2 = np.square(query[:, None, :] - a[None, :, :]).sum(axis=2)
            reference.append(logsumexp(-d2 / (2 * bandwidth**2), axis=1)
                             - np.log(len(X)) - X.shape[1] * np.log(bandwidth * np.sqrt(2*np.pi)))
        reference = np.asarray(reference).T
        assert_allclose(kde.decision_function(query), reference, atol=1e-10)
        assert_array_equal(kde.predict(query), np.unique(y)[reference.argmax(axis=1)])
        cases += 1
    # Artificial trees guarantee a majority decision and an alphabetical tie.
    class FixedTree:
        def __init__(self, pred):
            self.pred = pred
        def predict(self, X, check_input=False):
            return np.asarray(self.pred)
    class Forest:
        estimators_ = [FixedTree([0, 1, 2]), FixedTree([0, 2, 1]), FixedTree([1, 1, 0])]
    ensemble = VotingTreeEnsemble()
    ensemble.classes_ = np.array(['A', 'B', 'C'])
    ensemble.forest_ = Forest()
    assert_array_equal(ensemble.predict(np.zeros((3, 2))), ['A', 'B', 'A'])
    # Evaluation canary: changing evaluation values cannot change fitted representations.
    fit = rng.normal(size=(128, 132))
    fit[:, -1] = 0
    evaluate = rng.normal(size=(12, 132))
    with threadpool_limits(limits=4):
        first, a = representations(fit, evaluate, list(range(128)), list(range(12)))
        second, b = representations(fit, evaluate + 100000, list(range(128)), list(range(12)))
    assert a['scaler_mean_sha256'] == b['scaler_mean_sha256']
    assert_allclose(a['pca_explained_variance_ratio'], b['pca_explained_variance_ratio'], atol=0, rtol=0)
    for key in first:
        assert_allclose(first[key][0], second[key][0], atol=0, rtol=0)
    return {'gaussian_and_kde_reference_cases': cases,
            'hard_vote_and_tie_control': True, 'evaluation_preprocessing_canary': True}


def verify_report():
    result, selection = read('results.json'), read('selection.json')
    summary = pd.read_csv(OUT / 'summary.csv')
    report = (OUT / 'report.md').read_text()
    handoff = (ROOT / 'PROJECT_HANDOFF.md').read_text()
    assert list(summary['model']) == EXPECTED
    for i, r in enumerate(result['results']):
        assert_allclose(summary.iloc[i]['test_accuracy'], r['accuracy'], atol=1e-14)
        assert_allclose(summary.iloc[i]['test_macro_f1'], r['macro_f1'], atol=1e-14)
        cv = next(c for c in selection['candidates'] if c['spec']['id'] == r['spec']['id'])
        row = (f"| {r['spec']['family']} | {100*cv['mean_accuracy']:.2f}% | {cv['mean_macro_f1']:.4f} | "
               f"{r['correct']}/161 | {100*r['accuracy']:.2f}% | {r['macro_f1']:.4f} | {r['fit_seconds']:.2f} |")
        assert row in report
        assert f"| {r['spec']['family']} | {r['correct']}/161 | {100*r['accuracy']:.2f}% | {r['macro_f1']:.4f} |" in handoff
    assert 'exposed holdout' in report
    assert 'hard majority voting' in report
    assert 'analysis/course_comparison/report.md' in handoff
    assert 'broader comparison of other course classifiers remains future work' not in handoff
    evidence = verify_references()
    print(json.dumps(evidence, sort_keys=True))
    print('COURSE_REPORT_VERIFIED')


if __name__ == '__main__':
    command = sys.argv[1]
    {'design': verify_design, 'metrics': verify_metrics, 'report': verify_report}[command]()
