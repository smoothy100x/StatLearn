"""Reproducible course-only comparison; select on training CV before test scoring.

Run from the project root: python3 analysis/compare_course_models.py
Existing historical pilot/holdout artifacts are never overwritten.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KernelDensity
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from pilot import RidgeLDA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/course_comparison'
FAMILIES = [
    'PCA + ordinary LDA', 'Regularized LDA', 'PCA + QDA',
    'PCA + regularized QDA', 'k-nearest neighbors',
    'Kernel density classifier', 'Classification tree',
    'Bagged classification trees', 'Random forest',
]
PCA_DIMENSIONS = [5, 10, 20, 30, 50, 100]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class GaussianDiscriminant(ClassifierMixin, BaseEstimator):
    """Week 8 MLE covariances, optionally adding Week 9 lambda I.

    No hidden pseudoinverse or automatic covariance shrinkage. Ordinary QDA
    is restricted to fewer PCA components than each fitting class's size.
    """
    def __init__(self, pooled=True, lam=0.0):
        self.pooled = pooled
        self.lam = lam

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.classes_, yi, counts = np.unique(y, return_inverse=True, return_counts=True)
        self.means_ = np.array([X[yi == k].mean(axis=0) for k in range(len(counts))])
        self.log_priors_ = np.log(counts / len(X))
        residual = X - self.means_[yi]
        if self.pooled:
            covariance = residual.T @ residual / len(X)
            covariances = [covariance for _ in counts]
        else:
            covariances = [residual[yi == k].T @ residual[yi == k] / counts[k]
                           for k in range(len(counts))]
        self.cholesky_ = [cholesky(c + self.lam * np.eye(X.shape[1]), lower=True)
                          for c in covariances]
        self.log_determinants_ = np.array([2 * np.log(np.diag(L)).sum()
                                          for L in self.cholesky_])
        return self

    def decision_function(self, X):
        scores = []
        for k, L in enumerate(self.cholesky_):
            z = solve_triangular(L, (np.asarray(X) - self.means_[k]).T, lower=True)
            scores.append(self.log_priors_[k] - .5 * self.log_determinants_[k]
                          - .5 * np.square(z).sum(axis=0))
        return np.asarray(scores).T

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]


class KernelDensityClassifier(ClassifierMixin, BaseEstimator):
    """Week 10: class-conditional Gaussian KDE, empirical priors, Bayes rule."""
    def __init__(self, bandwidth=10.0):
        self.bandwidth = bandwidth

    def fit(self, X, y):
        self.classes_, counts = np.unique(y, return_counts=True)
        self.log_priors_ = np.log(counts / len(y))
        self.densities_ = [KernelDensity(kernel='gaussian', bandwidth=self.bandwidth)
                           .fit(X[y == c]) for c in self.classes_]
        return self

    def decision_function(self, X):
        return np.column_stack([kde.score_samples(X) + prior for kde, prior
                                in zip(self.densities_, self.log_priors_)])

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]


class VotingTreeEnsemble(ClassifierMixin, BaseEstimator):
    """Week 6 bootstrap trees with literal hard majority voting.

    max_features=None implements bagging (all features considered per split);
    max_features='sqrt' implements random forest. Both have unpruned trees.
    """
    def __init__(self, n_estimators=100, max_features=None, min_samples_leaf=1):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        self.forest_ = RandomForestClassifier(
            n_estimators=self.n_estimators, max_features=self.max_features,
            min_samples_leaf=self.min_samples_leaf, criterion='gini',
            bootstrap=True, max_depth=None, ccp_alpha=0.0,
            random_state=42, n_jobs=8).fit(X, y)
        self.classes_ = self.forest_.classes_
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32, order='C')
        votes = np.zeros((len(X), len(self.classes_)), dtype=np.int32)
        for tree in self.forest_.estimators_:
                                                                            
            encoded = tree.predict(X, check_input=False).astype(np.intp)
            votes[np.arange(len(X)), encoded] += 1
                                                                                   
        return self.classes_[votes.argmax(axis=1)]


def candidate_specs():
    candidates = []
    def add(family, representation, params):
        candidates.append({'id': f'candidate_{len(candidates):03d}', 'family': family,
                           'representation': representation, 'params': params})
    for d in PCA_DIMENSIONS:
        add(FAMILIES[0], f'pca{d}', {'pooled': True, 'lam': 0.0})
    for lam in [.1, 1, 10, 100]:
        add(FAMILIES[1], 'scaled_genes', {'lam': lam})
    for d in [5, 10, 20, 30]:
        add(FAMILIES[2], f'pca{d}', {'pooled': False, 'lam': 0.0})
    for d in [5, 10, 20, 30]:
        for lam in [.1, 1, 10, 100]:
            add(FAMILIES[3], f'pca{d}', {'pooled': False, 'lam': lam})
    for d in ['scaled_genes', 'pca20', 'pca50', 'pca100']:
        for k in [1, 3, 5, 9, 15]:
            add(FAMILIES[4], d, {'n_neighbors': k})
    for d in [5, 10, 20]:
        for bandwidth in [1.0, 3.0, 10.0, 30.0, 100.0]:
            add(FAMILIES[5], f'pca{d}', {'bandwidth': bandwidth})
    for alpha in [0.0, .001, .003, .01, .03, .1]:
        for leaf in [1, 3]:
            add(FAMILIES[6], 'raw_genes', {'ccp_alpha': alpha, 'min_samples_leaf': leaf})
    for leaf in [1, 3]:
        add(FAMILIES[7], 'raw_genes', {'n_estimators': 100, 'max_features': None,
                                     'min_samples_leaf': leaf})
    for leaf in [1, 3]:
        add(FAMILIES[8], 'raw_genes', {'n_estimators': 300, 'max_features': 'sqrt',
                                     'min_samples_leaf': leaf})
    add('Majority baseline', 'raw_genes', {})
    return candidates


def estimator(spec):
    family, params = spec['family'], spec['params']
    if family in [FAMILIES[0], FAMILIES[2], FAMILIES[3]]:
        return GaussianDiscriminant(**params)
    if family == FAMILIES[1]:
        return RidgeLDA(**params)
    if family == FAMILIES[4]:
        return KNeighborsClassifier(**params, weights='uniform', metric='euclidean',
                                    algorithm='brute', n_jobs=4)
    if family == FAMILIES[5]:
        return KernelDensityClassifier(**params)
    if family == FAMILIES[6]:
        return DecisionTreeClassifier(**params, criterion='gini', random_state=42)
    if family in [FAMILIES[7], FAMILIES[8]]:
        return VotingTreeEnsemble(**params)
    if family == 'Majority baseline':
        return DummyClassifier(strategy='most_frequent')
    raise ValueError(family)


def representations(X_fit, X_evaluate, fit_ids, evaluate_ids):
    start = time.perf_counter()
    vt = VarianceThreshold(0.0)
    raw_fit = vt.fit_transform(X_fit)
    raw_evaluate = vt.transform(X_evaluate)
    scaler = StandardScaler()
    scaled_fit = scaler.fit_transform(raw_fit)
    scaled_evaluate = scaler.transform(raw_evaluate)
    pca = PCA(n_components=max(PCA_DIMENSIONS), svd_solver='randomized',
              random_state=42, iterated_power=4, n_oversamples=10, whiten=False)
                                                                                
    pca.fit(scaled_fit)
    projected_fit, projected_evaluate = pca.transform(scaled_fit), pca.transform(scaled_evaluate)
    arrays = {'raw_genes': (raw_fit, raw_evaluate),
              'scaled_genes': (scaled_fit, scaled_evaluate)}
    arrays.update({f'pca{d}': (projected_fit[:, :d], projected_evaluate[:, :d])
                   for d in PCA_DIMENSIONS})
    audit = {'fit_ids': list(fit_ids), 'evaluate_ids': list(evaluate_ids),
             'features_input': X_fit.shape[1], 'features_retained': raw_fit.shape[1],
             'constant_features_removed': X_fit.shape[1] - raw_fit.shape[1],
             'pca_explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
             'pca_fit_mean_max_abs': float(np.abs(pca.mean_).max()),
             'scaler_mean_sha256': hashlib.sha256(scaler.mean_.tobytes()).hexdigest(),
             'seconds': time.perf_counter() - start}
    return arrays, audit


def metric_record(y, pred, ids, classes):
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, labels=classes, average='macro', zero_division=0)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'correct': int(np.sum(y == pred)),
            'confusion_matrix': confusion_matrix(y, pred, labels=classes).tolist(),
            'per_class': classification_report(y, pred, labels=classes,
                                                output_dict=True, zero_division=0),
            'predictions': [{'sample_id': str(i), 'actual': str(a), 'predicted': str(p)}
                            for i, a, p in zip(ids, y, pred)],
            'mistakes': [{'sample_id': str(i), 'actual': str(a), 'predicted': str(p)}
                         for i, a, p in zip(ids, y, pred) if a != p]}


def load_data():
    data = pd.read_csv(ROOT / 'TCGA-PANCAN-HiSeq/data.csv', index_col=0)
    labels = pd.read_csv(ROOT / 'TCGA-PANCAN-HiSeq/labels.csv', index_col=0)
    split = json.loads((ROOT / 'analysis/split.json').read_text())
    assert data.index.is_unique and labels.index.is_unique
    assert set(data.index) == set(labels.index) == set(split['train_ids'] + split['test_ids'])
    assert not set(split['train_ids']) & set(split['test_ids'])
    assert all(str(c).startswith('gene_') for c in data.columns)
    assert np.isfinite(data.to_numpy()).all()
    return data, labels['Class'], split


def render_report(results):
    plan = json.loads((OUT / 'plan.json').read_text())
    selected = json.loads((OUT / 'selection.json').read_text())
    cv_by_id = {c['spec']['id']: c for c in selected['candidates']}
    lines = ['# Course classifier comparison', '',
             '801 samples; 20,531 gene measurements; five tumor classes. The original saved split is retained: 640 training samples and 161 test samples.', '',
             '**Test status:** this test set was evaluated in an earlier experiment. The new configurations were selected using training-only five-fold CV and frozen before this run scored test samples. These are additional comparisons on an exposed holdout, not a new independent final test. CV results are used for selection and are not nested-CV estimates.', '',
             '| Model | Mean CV accuracy | Mean CV macro-F1 | Test correct | Test accuracy | Test macro-F1 | Fit seconds |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in results['results']:
        cv = cv_by_id[r['spec']['id']]
        lines.append(f"| {r['spec']['family']} | {100*cv['mean_accuracy']:.2f}% | {cv['mean_macro_f1']:.4f} | {r['correct']}/161 | {100*r['accuracy']:.2f}% | {r['macro_f1']:.4f} | {r['fit_seconds']:.2f} |")
    lines += ['', '## Selection and preprocessing', '',
              'Each family is selected by highest mean training-CV macro-F1, then mean accuracy. Exact ties retain the first declared candidate. The folds are StratifiedKFold(5, shuffle=True, random_state=2026), matching the earlier pilot. Fold predictions, candidate grids and fit/evaluation sample IDs are saved.', '',
              'Within each fitting fold, remove constant genes with VarianceThreshold(0). Scale genes to zero mean and unit variance for discriminant analysis, kNN and KDE. Trees use filtered expression values without scaling or PCA. No ANOVA selection, label-informed feature filtering, extra log transform or oversampling is used.', '',
              'PCA is fitted only to the fitting fold, without whitening. One deterministic randomized 100-component basis (seed 42, four power iterations, ten oversamples) supplies nested prefixes for all PCA candidates. Both fitting and evaluation data use PCA.transform. This sharing avoids repeated calculation without sharing information across folds. QDA dimensions stay below every fitting class size.', '',
              'LDA and QDA use the maximum-likelihood covariance denominators in Week 8: n for pooled within-class covariance and n_k for a class covariance. Ordinary LDA has lambda=0, and is distinct from regularized LDA. Regularized LDA and QDA add lambda I as in Week 9. Regularized LDA uses the existing Woodbury implementation on all scaled, nonconstant genes; QDA variants use PCA.', '',
              'kNN uses Euclidean distances and uniform neighbor votes. KDA here means a kernel density classifier: one Gaussian KDE per class, empirical class priors and the largest log-prior-plus-log-density. Its bandwidth is shared across classes and selected by classification CV.', '',
              'Classification trees use Gini impurity, and CV chooses leaf size and cost-complexity pruning penalty (including zero). Bagging uses 100 bootstrap trees with every feature considered at each split; random forest uses 300 bootstrap trees with sqrt(p) features considered per split. Both ensembles use literal hard majority voting, matching Week 6; alphabetical class order resolves ties. No depth limits or pruning are applied to ensemble trees.', '',
              '**Implementation distinction from the earlier forest:** historical results used sklearn probability averaging. The course comparison uses hard majority voting, so its forest is explicitly labeled as a separate implementation. The old artifacts remain intact. Ensemble sizes differ and were fixed for computational budget; this is a classifier comparison, not a controlled experiment isolating feature randomness.', '',
              '## Selected configurations', '']
    for r in results['results']:
        lines.append(f"- **{r['spec']['family']}**: representation `{r['spec']['representation']}`; parameters `{json.dumps(r['spec']['params'], sort_keys=True)}`.")
    lines += ['', '## Test errors and class recall', '']
    for r in results['results']:
        recalls = ', '.join(f"{c} {100*r['per_class'][c]['recall']:.2f}%" for c in results['classes'])
        mistakes = '; '.join(f"{e['sample_id']}: {e['actual']} -> {e['predicted']}" for e in r['mistakes']) or 'None'
        lines.extend([f"### {r['spec']['family']}", '', f'Recall: {recalls}.', '', f'Errors: {mistakes}.', ''])
    lines += ['## Course references', '',
              '- PCA: notes/W01_L02.pdf, PDF page 3.',
              '- LDA and QDA, including multiclass rules and MLE covariance: notes/W08.pdf, PDF pages 6-8.',
              '- Covariance + lambda I regularization: notes/W09.pdf, PDF pages 2-3.',
              '- Classification trees and pruning: notes/W05.pdf.',
              '- Bootstrap aggregation, random feature subsets and classification voting: notes/W06.pdf, PDF pages 5-7.',
              '- Kernel density classification and kNN: notes/W10.pdf.', '',
              '## Computation and interpretation', '',
              f"Compute environment: {json.dumps(plan['environment'], sort_keys=True)}.", '',
              f"Total recorded run time: {results['seconds']:.2f} seconds. Shared final preprocessing: {results['final_preprocessing']['seconds']:.2f} seconds. The table gives estimator fit time after shared preprocessing; these timings are not isolated hardware benchmarks.", '',
              'CPU was used because this session cannot initialize CUDA. The system identifies an RTX 3050 Laptop GPU and an NVIDIA driver, but no /dev/nvidia* devices are exposed to this terminal. No driver changes were attempted.', '',
              'One test error changes accuracy by 100/161 = approximately 0.62 percentage points. Macro-F1 gives each class equal weight. Near-perfect scores describe this collection and split; missing patient/batch metadata and the absence of an external cohort limit generalization claims. This is tumor-type classification, not cancer-versus-healthy detection.', '',
              '## Reproduce and verify', '',
              'Run `python3 analysis/compare_course_models.py` only in a fresh output directory or after explicitly archiving the existing course_comparison artifacts; it refuses to overwrite a completed evaluation. Historical pilot and holdout artifacts are not modified.', '',
              'Read-only verification: `python3 analysis/verify_course_comparison.py design`, `python3 analysis/verify_course_comparison.py metrics`, and `python3 analysis/verify_course_comparison.py report`. Full predictions, confusion matrices, per-class precision/recall/F1, warnings, source hashes, selection and model configurations are saved as JSON.', '']
    (OUT / 'report.md').write_text('\n'.join(lines))
    rows = []
    for r in results['results']:
        cv = cv_by_id[r['spec']['id']]
        rows.append({'model': r['spec']['family'], 'cv_accuracy': cv['mean_accuracy'],
                     'cv_macro_f1': cv['mean_macro_f1'], 'test_correct': r['correct'],
                     'test_total': len(r['predictions']), 'test_accuracy': r['accuracy'],
                     'test_macro_f1': r['macro_f1'], 'test_balanced_accuracy': r['balanced_accuracy'],
                     'fit_seconds': r['fit_seconds'], 'predict_seconds': r['predict_seconds'],
                     'representation': r['spec']['representation'],
                     'parameters': json.dumps(r['spec']['params'], sort_keys=True)})
    pd.DataFrame(rows).to_csv(OUT / 'summary.csv', index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'results.json').exists(), 'Completed evaluation exists; refusing to overwrite.'
    assert not (OUT / 'plan.json').exists(), 'Existing run plan found; inspect it before rerunning.'
    started = time.perf_counter()
    data, labels, split = load_data()
    train_ids, test_ids = split['train_ids'], split['test_ids']
    X_train = data.loc[train_ids].to_numpy(dtype=np.float64)
    y_train = labels.loc[train_ids].to_numpy()
    classes = np.unique(y_train).tolist()
    candidates = candidate_specs()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(X_train, y_train))
    import torch
    smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
    plan = {'created_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
            'source_hashes': {p: digest(ROOT / p) for p in [
                'TCGA-PANCAN-HiSeq/data.csv', 'TCGA-PANCAN-HiSeq/labels.csv',
                'analysis/split.json', 'analysis/compare_course_models.py']},
            'families': FAMILIES, 'candidates': candidates, 'train_ids': train_ids,
            'test_ids': test_ids, 'classes': classes,
            'selection_rule': 'Highest mean CV macro-F1, then accuracy, then first declared candidate.',
            'test_previously_exposed': True, 'test_used_for_selection': False,
            'n_splits': 5, 'cv_random_state': 2026,
            'pca': {'max_components': 100, 'svd_solver': 'randomized', 'random_state': 42,
                    'iterated_power': 4, 'n_oversamples': 10, 'whiten': False},
            'folds': [{'fold': i + 1, 'fit_ids': [train_ids[j] for j in a],
                       'validation_ids': [train_ids[j] for j in b]} for i, (a, b) in enumerate(folds)],
            'environment': {'python': platform.python_version(), 'executable': sys.executable,
                            'numpy': np.__version__, 'scipy': scipy.__version__,
                            'sklearn': sklearn.__version__, 'torch': torch.__version__,
                            'cuda_build': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
                            'nvidia_smi_exit': smi.returncode, 'threads_blas': 4, 'jobs_ensemble': 8}}
    write_json(OUT / 'plan.json', plan)
    records = {c['id']: {'spec': c, 'folds': []} for c in candidates}
    preprocessing = []
    with threadpool_limits(limits=4):
        for fold, (fit_idx, val_idx) in enumerate(folds, 1):
            print(f'FOLD {fold}/5: preprocessing fitting rows only', flush=True)
            fit_ids = [train_ids[j] for j in fit_idx]
            val_ids = [train_ids[j] for j in val_idx]
            arrays, audit = representations(X_train[fit_idx], X_train[val_idx], fit_ids, val_ids)
            audit['fold'] = fold
            preprocessing.append(audit)
            previous_family = None
            for c in candidates:
                if c['family'] != previous_family:
                    print(f"  {c['family']}", flush=True)
                    previous_family = c['family']
                model = estimator(c)
                a, b = arrays[c['representation']]
                t = time.perf_counter()
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter('always')
                    model.fit(a, y_train[fit_idx])
                    fit_seconds = time.perf_counter() - t
                    t = time.perf_counter()
                    pred = model.predict(b)
                    predict_seconds = time.perf_counter() - t
                score = metric_record(y_train[val_idx], pred, val_ids, classes)
                score.update({'fold': fold, 'fit_seconds': fit_seconds,
                              'predict_seconds': predict_seconds,
                              'warnings': sorted({str(w.message) for w in ws})})
                records[c['id']]['folds'].append(score)
            write_json(OUT / 'cv_progress.json', {'completed_folds': fold,
                       'preprocessing': preprocessing, 'candidates': list(records.values())})
            print(f'FOLD {fold} finished; elapsed {time.perf_counter()-started:.1f}s', flush=True)
            del arrays
        for r in records.values():
            r['mean_accuracy'] = float(np.mean([f['accuracy'] for f in r['folds']]))
            r['mean_macro_f1'] = float(np.mean([f['macro_f1'] for f in r['folds']]))
        chosen = {}
        for family in FAMILIES + ['Majority baseline']:
            choices = [r for r in records.values() if r['spec']['family'] == family]
            best = max(choices, key=lambda r: (r['mean_macro_f1'], r['mean_accuracy']))
            chosen[family] = best['spec']['id']
            print(f"CHOSEN {family}: {best['spec']['representation']} {best['spec']['params']} "
                  f"CV accuracy {100*best['mean_accuracy']:.3f}%", flush=True)
        selection = {'created_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
                     'plan_sha256': digest(OUT / 'plan.json'),
                     'frozen_before_this_run_test_scoring': True,
                     'test_previously_exposed': True, 'test_used_for_selection': False,
                     'chosen': chosen, 'preprocessing': preprocessing,
                     'candidates': list(records.values())}
        write_json(OUT / 'selection.json', selection)
                                                                                
        arrays, audit = representations(X_train, data.loc[test_ids].to_numpy(dtype=np.float64),
                                        train_ids, test_ids)
        y_test = labels.loc[test_ids].to_numpy()
        result = {'created_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
                  'selection_sha256': digest(OUT / 'selection.json'),
                  'plan_sha256': digest(OUT / 'plan.json'), 'classes': classes,
                  'test_previously_exposed': True, 'test_used_for_selection': False,
                  'n_training': len(train_ids), 'n_test': len(test_ids),
                  'final_preprocessing': audit, 'results': []}
        for family, candidate_id in chosen.items():
            c = records[candidate_id]['spec']
            a, b = arrays[c['representation']]
            model = estimator(c)
            t = time.perf_counter()
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always')
                model.fit(a, y_train)
                fit_seconds = time.perf_counter() - t
                t = time.perf_counter()
                pred = model.predict(b)
                predict_seconds = time.perf_counter() - t
            r = metric_record(y_test, pred, test_ids, classes)
            r.update({'spec': c, 'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds,
                      'warnings': sorted({str(w.message) for w in ws})})
            if isinstance(model, VotingTreeEnsemble):
                soft = model.forest_.predict(b)
                r['hard_vs_probability_averaging_disagreements'] = int(np.sum(pred != soft))
            if isinstance(model, DecisionTreeClassifier):
                r['tree_depth'] = int(model.get_depth())
                r['tree_leaves'] = int(model.get_n_leaves())
            result['results'].append(r)
            print(f"TEST {family}: {r['correct']}/161 = {100*r['accuracy']:.2f}% "
                  f"macro-F1 {r['macro_f1']:.4f}", flush=True)
        result['seconds'] = time.perf_counter() - started
        write_json(OUT / 'results.json', result)
        render_report(result)
        print(f"COURSE_COMPARISON_FINISHED in {result['seconds']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
