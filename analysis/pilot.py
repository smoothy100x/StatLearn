"""Training-only pilot for choosing a project approach; never evaluates the test set."""
import json
import os
import subprocess
import time
import warnings
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis'


class RidgeLDA(ClassifierMixin, BaseEstimator):
    """Week 9 covariance S + lambda I, solved in sample space for p >> n."""
    def __init__(self, lam=1.0):
        self.lam = lam

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.classes_, yi, counts = np.unique(y, return_inverse=True, return_counts=True)
        means = np.array([X[yi == j].mean(0) for j in range(len(counts))])
                                                                      
        R = (X - means[yi]) / np.sqrt(len(X))
        gram = R @ R.T
        gram.flat[::len(X) + 1] += self.lam
                                                                                   
        self.coef_ = ((means.T - R.T @ solve(gram, R @ means.T, assume_a='pos')) / self.lam).T
        self.intercept_ = -0.5 * (means * self.coef_).sum(1) + np.log(counts / counts.sum())
        return self

    def predict(self, X):
        return self.classes_[np.argmax(X @ self.coef_.T + self.intercept_, axis=1)]


def build_candidates():
    """The fixed 17 configurations used in the original training-only pilot."""
    candidates = []
    for C in [.01, .1, 1]:
        candidates.append((f'linear_svm_all_C{C}', 'research', make_pipeline(
            VarianceThreshold(), StandardScaler(), LinearSVC(C=C, dual=True, max_iter=10000, random_state=42))))
    for C in [.01, .1, 1]:
        candidates.append((f'linear_svm_ANOVA500_C{C}', 'research', make_pipeline(
            VarianceThreshold(), SelectKBest(f_classif, k=500), StandardScaler(),
            LinearSVC(C=C, dual=True, max_iter=10000, random_state=42))))
    for lam in [.1, 1, 10, 100]:
        candidates.append((f'regularized_lda_all_lambda{lam}', 'notes_W09', make_pipeline(
            VarianceThreshold(), StandardScaler(), RidgeLDA(lam=lam))))
    for components in [20, 50, 100]:
        candidates.append((f'PCA{components}_regularized_lda_lambda1', 'notes_W01_L02_W09', make_pipeline(
            VarianceThreshold(), StandardScaler(), PCA(n_components=components, svd_solver='randomized', random_state=42),
            RidgeLDA(lam=1))))
    for leaf in [1, 3]:
        candidates.append((f'random_forest_leaf{leaf}', 'notes_W06', make_pipeline(
            VarianceThreshold(), RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf,
            max_features='sqrt', n_jobs=4, random_state=42))))
                                                                                                        
    for C in [.1, 1]:
        candidates.append((f'elastic_net_logistic_ANOVA500_C{C}', 'research', make_pipeline(
            VarianceThreshold(), SelectKBest(f_classif, k=500), StandardScaler(),
            LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=.5,
            C=C, max_iter=5000, tol=1e-3, random_state=42))))
    return candidates


def main():
    data_path = ROOT / 'TCGA-PANCAN-HiSeq/data.csv'
    label_path = ROOT / 'TCGA-PANCAN-HiSeq/labels.csv'
    data = pd.read_csv(data_path, index_col=0)
    labels = pd.read_csv(label_path, index_col=0)
    assert data.index.is_unique and labels.index.is_unique
    assert set(data.index) == set(labels.index)
    y = labels.loc[data.index, 'Class'].to_numpy()
    X = data.to_numpy(dtype=np.float64)
    indices = np.arange(len(y))
    train, test = train_test_split(indices, test_size=.2, stratify=y, random_state=42)
    split = {'seed': 42, 'train_ids': data.index[train].tolist(), 'test_ids': data.index[test].tolist(),
             'note': 'Test rows never passed to any model or scored in this exploratory pilot.'}
    (OUT / 'split.json').write_text(json.dumps(split, indent=2))
    import torch
    smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
    audit = {'samples': len(y), 'genes': X.shape[1], 'classes': pd.Series(y).value_counts().to_dict(),
             'missing_values': int(data.isna().sum().sum()), 'nonfinite_values': int((~np.isfinite(X)).sum()),
             'duplicate_samples': int(data.duplicated().sum()),
             'constant_genes_full_descriptive': int((np.ptp(X, axis=0) == 0).sum()),
             'range_descriptive': [float(X.min()), float(X.max())],
             'non_integer_fraction_descriptive': float(np.mean(X != np.floor(X))),
             'train_samples': len(train), 'test_samples': len(test),
             'torch_version': torch.__version__, 'torch_cuda_build': torch.version.cuda,
             'cuda_available': torch.cuda.is_available(), 'nvidia_smi_exit': smi.returncode,
             'nvidia_smi_output': (smi.stdout + smi.stderr).strip(),
             'test_evaluated': False}
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)
                                                      
    Xt, yt = X[train], y[train]
    cv = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(Xt, yt))
    candidates = build_candidates()
    results = []
    with threadpool_limits(limits=4):
        for name, source, model in candidates:
            started = time.time()
            scores = []
            caught = []
            for fit_idx, val_idx in cv:
                with warnings.catch_warnings(record=True) as ws:
                    model.fit(Xt[fit_idx], yt[fit_idx])
                    pred = model.predict(Xt[val_idx])
                caught.extend(str(w.message) for w in ws)
                scores.append({'accuracy': accuracy_score(yt[val_idx], pred),
                               'balanced_accuracy': balanced_accuracy_score(yt[val_idx], pred),
                               'macro_f1': f1_score(yt[val_idx], pred, average='macro')})
            record = {'name': name, 'source': source, 'folds': scores,
                      'mean_macro_f1': float(np.mean([s['macro_f1'] for s in scores])),
                      'mean_accuracy': float(np.mean([s['accuracy'] for s in scores])),
                      'seconds': time.time() - started, 'warnings': sorted(set(caught))}
            results.append(record)
            print(name, f"accuracy={record['mean_accuracy']:.4f} macroF1={record['mean_macro_f1']:.4f}",
                  f"seconds={record['seconds']:.1f}", 'warnings:',len(caught), flush=True)
            (OUT / 'pilot_results.json').write_text(json.dumps({'design': 'One training-only five-fold CV; exploratory model selection, not unbiased test estimates.',
                'test_evaluated': False, 'n_training':len(train), 'n_held_out':len(test), 'results':results}, indent=2))


if __name__ == '__main__':
    main()
