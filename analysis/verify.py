"""Independent checks of the audit and the final short recommendation."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit():
    import numpy as np
    import torch
    from pilot import RidgeLDA

    evidence = json.loads((ROOT / 'analysis/audit.json').read_text())
    with (ROOT / 'TCGA-PANCAN-HiSeq/data.csv').open(newline='') as stream:
        rows = csv.reader(stream)
        header = next(rows)
        ids, values = [], []
        for row in rows:
            assert len(row) == len(header)
            ids.append(row[0])
            values.append([float(v) for v in row[1:]])
    X = np.asarray(values)
    with (ROOT / 'TCGA-PANCAN-HiSeq/labels.csv').open(newline='') as stream:
        reader = csv.reader(stream)
        next(reader)
        labels = dict(reader)
    assert evidence['samples'] == len(ids)
    assert evidence['genes'] == len(header) - 1
    assert evidence['classes'] == dict(Counter(labels.values()))
    assert set(ids) == set(labels) and len(set(ids)) == len(ids)
    assert evidence['nonfinite_values'] == int((~np.isfinite(X)).sum())
    assert evidence['missing_values'] == int(np.isnan(X).sum())
    assert evidence['constant_genes_full_descriptive'] == int((np.ptp(X, axis=0) == 0).sum())
    assert evidence['duplicate_samples'] == len(X) - len(np.unique(X, axis=0))
    assert evidence['range_descriptive'] == [float(X.min()), float(X.max())]
    assert evidence['cuda_available'] == torch.cuda.is_available()
    split = json.loads((ROOT / 'analysis/split.json').read_text())
    train_ids, test_ids = set(split['train_ids']), set(split['test_ids'])
    assert not train_ids.intersection(test_ids)
    assert train_ids.union(test_ids) == set(ids)
    assert evidence['train_samples'] == len(train_ids)
    assert evidence['test_samples'] == len(test_ids)
    assert evidence['test_evaluated'] is False

    # Positive controls for the same absence measurements used above.
    control = np.array([[1., 2.], [1., 2.], [1., np.nan]])
    assert int((~np.isfinite(control)).sum()) == 1
    assert int(np.isnan(control).sum()) == 1
    assert len(control) - len(np.unique(control, axis=0)) == 1
    assert int((np.ptp(control, axis=0) == 0).sum()) == 1

    # Verify the efficient implementation against an independent dense calculation.
    rng = np.random.default_rng(23)
    small = rng.normal(size=(18, 9))
    y = np.repeat(['a', 'b', 'c'], 6)
    means = np.array([small[y == c].mean(0) for c in np.unique(y)])
    resid = small - means[np.repeat(np.arange(3), 6)]
    for lam in [.1, 1, 10, 100]:
        fitted = RidgeLDA(lam=lam).fit(small, y)
        direct = np.linalg.solve(resid.T @ resid / len(y) + lam * np.eye(9), means.T).T
        np.testing.assert_allclose(fitted.coef_, direct, rtol=1e-10, atol=1e-10)
    print('AUDIT_VERIFIED')


def answer():
    text = (ROOT / 'analysis/recommendation.md').read_text()
    visible = re.sub(r':codex-file-citation\{[^}]*\}', '', text)
    visible = re.sub(r'\[([^]]+)\]\([^)]*\)', r'\1', visible)
    count = len(visible.split())
    assert count <= 200, count
    assert '1.' in text and '2.' in text
    assert 'SVM' in text and 'LDA' in text
    assert 'test' in text.lower() and 'fold' in text.lower()
    assert 'GPU' in text or 'CUDA' in text
    assert 'notes/W09.pdf' in text and 'notes/W06.pdf' in text
    print(f'Words: {count}')
    print('ANSWER_VERIFIED')


if __name__ == '__main__':
    {'audit': audit, 'answer': answer}[sys.argv[1]]()
