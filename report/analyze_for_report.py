"""Training-only explanatory diagnostics; never tunes against the exposed test set."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from compare_course_models import VotingTreeEnsemble
from pilot import RidgeLDA

OUT = ROOT / 'report/evidence'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def interval(k, n):
    return [float(beta.ppf(.025, k, n-k+1)) if k else 0.0,
            float(beta.ppf(.975, k+1, n-k)) if k < n else 1.0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'diagnostics.json').exists(), 'Diagnostics already saved.'
    start = time.perf_counter()
    data = pd.read_csv(ROOT / 'TCGA-PANCAN-HiSeq/data.csv', index_col=0)
    labels = pd.read_csv(ROOT / 'TCGA-PANCAN-HiSeq/labels.csv', index_col=0)['Class']
    split = json.loads((ROOT / 'analysis/split.json').read_text())
    results = json.loads((ROOT / 'analysis/course_comparison/results.json').read_text())
    selection = json.loads((ROOT / 'analysis/course_comparison/selection.json').read_text())
    train_ids, test_ids = split['train_ids'], split['test_ids']
    X = data.loc[train_ids].to_numpy(dtype=np.float64)
    y = labels.loc[train_ids].to_numpy()
    classes = np.unique(y).tolist()
    vt = VarianceThreshold(0.0)
    raw = vt.fit_transform(X)
    scaler = StandardScaler()
    z = scaler.fit_transform(raw)
    with threadpool_limits(limits=4):
        pca = PCA(n_components=100, svd_solver='randomized', random_state=42,
                  iterated_power=4, n_oversamples=10, whiten=False).fit(z)
        scores = pca.transform(z)
    variances = X.var(axis=0)
    top_idx = np.argsort(variances)[-40:][::-1]
    top = X[:, top_idx]
    top_z = (top - top.mean(axis=0)) / top.std(axis=0)
    bins = np.linspace(0, 21, 71)
    hist, edges = np.histogram(X, bins=bins)
    facts = {'n_samples': len(data), 'n_features': data.shape[1],
             'train_n': len(train_ids), 'test_n': len(test_ids), 'class_order': classes,
             'class_counts': labels.value_counts().to_dict(),
             'train_counts': labels.loc[train_ids].value_counts().to_dict(),
             'test_counts': labels.loc[test_ids].value_counts().to_dict(),
             'missing_values': int(data.isna().to_numpy().sum()),
             'nonfinite_values': int((~np.isfinite(data.to_numpy())).sum()),
             'exact_duplicate_rows': int(data.duplicated().sum()),
             'constant_genes_all_descriptive': int((np.ptp(data.to_numpy(), axis=0) == 0).sum()),
             'constant_genes_training': int((~vt.get_support()).sum()),
             'genes_retained_training': int(vt.get_support().sum()),
             'training_zero_fraction': float(np.mean(X == 0)),
             'training_value_min_max': [float(X.min()), float(X.max())],
             'p_to_n_training': float(raw.shape[1] / len(X)),
             'one_test_error_percentage_points': 100 / len(test_ids),
             'pca_variance_cumulative': {str(d): float(pca.explained_variance_ratio_[:d].sum())
                                       for d in [2, 5, 10, 20, 30, 50, 100]},
             'results': []}
    for r in results['results']:
        cv = next(c for c in selection['candidates'] if c['spec']['id'] == r['spec']['id'])
        facts['results'].append({'family': r['spec']['family'], 'spec': r['spec'],
                                'correct': r['correct'], 'n_test': len(test_ids),
                                'test_accuracy': r['accuracy'], 'test_macro_f1': r['macro_f1'],
                                'cv_accuracy': cv['mean_accuracy'], 'cv_macro_f1': cv['mean_macro_f1'],
                                'cv_accuracy_sd': float(np.std([f['accuracy'] for f in cv['folds']], ddof=1)),
                                'interval95': interval(r['correct'], len(test_ids))})
    save(OUT / 'facts.json', facts)
    np.savez_compressed(OUT / 'exploration.npz', sample_ids=np.asarray(train_ids), labels=np.asarray(y, dtype=str),
                        scores=scores[:, :3], pca_variance=pca.explained_variance_ratio_,
                        histogram_counts=hist, histogram_edges=edges,
                        variance=variances, sample_mean=X.mean(axis=1),
                        top_gene_names=data.columns[top_idx].to_numpy(dtype=str),
                        top_gene_z=top_z,
                        class_gene_means=np.asarray([top_z[y == c].mean(axis=0) for c in classes]))
    print('EDA saved; learning curves starting', flush=True)
    fractions = [.1, .2, .4, .6, .8, 1.0]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y))
    diagnostics = {'design': 'Post-selection, fixed-parameter explanatory diagnostics on training folds only; not nested CV.',
                   'training_ids': train_ids, 'excluded_test_ids': test_ids,
                   'fractions': fractions, 'records': [], 'forest_prefix_curves': [],
                   'source_hashes': {name: sha(ROOT / name) for name in [
                       'TCGA-PANCAN-HiSeq/data.csv', 'TCGA-PANCAN-HiSeq/labels.csv',
                       'analysis/split.json', 'analysis/course_comparison/results.json',
                       'analysis/course_comparison/selection.json', 'analysis/compare_course_models.py']}}
    with threadpool_limits(limits=4):
        for fold, (outer_fit, val) in enumerate(folds, 1):
            for fraction in fractions:
                n = int(np.floor(len(outer_fit) * fraction))
                if fraction == 1:
                    fit = outer_fit
                else:
                    fit, _ = train_test_split(outer_fit, train_size=n, stratify=y[outer_fit],
                                               random_state=8700 + fold)
                assert not set(data.loc[train_ids].index[fit]) & set(test_ids)
                fold_filter = VarianceThreshold(0.0)
                a = fold_filter.fit_transform(X[fit])
                b = fold_filter.transform(X[val])
                fold_scaler = StandardScaler()
                az, bz = fold_scaler.fit_transform(a), fold_scaler.transform(b)
                models = [('Regularized LDA', RidgeLDA(.1), az, bz),
                          ('kNN (k=3)', KNeighborsClassifier(n_neighbors=3, algorithm='brute', n_jobs=4), az, bz),
                          ('Random forest', VotingTreeEnsemble(300, 'sqrt', 1), a, b)]
                for family, model, aa, bb in models:
                    tick = time.perf_counter()
                    model.fit(aa, y[fit])
                    pt, pv = model.predict(aa), model.predict(bb)
                    record = {'family': family, 'fold': fold, 'fraction': fraction,
                              'n_fit': len(fit), 'fit_ids': [train_ids[i] for i in fit],
                              'validation_ids': [train_ids[i] for i in val],
                              'training_actual': y[fit].tolist(), 'training_predicted': pt.tolist(),
                              'validation_actual': y[val].tolist(), 'validation_predicted': pv.tolist(),
                              'training_accuracy': float(accuracy_score(y[fit], pt)),
                              'validation_accuracy': float(accuracy_score(y[val], pv)),
                              'seconds': time.perf_counter() - tick}
                    diagnostics['records'].append(record)
                    if family == 'Random forest' and fraction == 1:
                        votes = np.zeros((len(val), len(classes)), dtype=np.int32)
                        encoded_b = np.asarray(b, dtype=np.float32, order='C')
                        for number, tree in enumerate(model.forest_.estimators_, 1):
                            encoded = tree.predict(encoded_b, check_input=False).astype(int)
                            votes[np.arange(len(val)), encoded] += 1
                            if number in [1, 5, 10, 25, 50, 100, 200, 300]:
                                pred = model.classes_[votes.argmax(axis=1)]
                                diagnostics['forest_prefix_curves'].append({
                                    'fold': fold, 'n_trees': number,
                                    'validation_ids': [train_ids[i] for i in val],
                                    'actual': y[val].tolist(), 'predicted': pred.tolist(),
                                    'accuracy': float(accuracy_score(y[val], pred))})
                print(f'Fold {fold}/5: n={len(fit)}, fraction={fraction}', flush=True)
            save(OUT / 'diagnostics_progress.json', diagnostics)
    diagnostics['seconds'] = time.perf_counter() - start
    save(OUT / 'diagnostics.json', diagnostics)
    print('REPORT_DIAGNOSTICS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
