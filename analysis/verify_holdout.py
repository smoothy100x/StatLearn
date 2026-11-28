"""Recompute holdout metrics from saved individual predictions and source labels."""
import ast
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/holdout'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roster():
    from evaluate_holdout import normalize
    from pilot import build_candidates
    manifest = json.loads((OUT / 'manifest.json').read_text())
    pilot = json.loads((ROOT / 'analysis/pilot_results.json').read_text())
    split = json.loads((ROOT / 'analysis/split.json').read_text())
    configs = build_candidates()
    assert [c['name'] for c in manifest['candidates']] == [r['name'] for r in pilot['results']]
    assert manifest['candidates'] == [{'name': n, 'source': s, 'configuration': normalize(m)} for n,s,m in configs]
    assert len(configs) == len(pilot['results']) and len(configs) > 0
    assert len(split['train_ids']) == manifest['n_training'] == pilot['n_training']
    assert len(split['test_ids']) == manifest['n_test'] == pilot['n_held_out']
    assert manifest['test_retuning'] is False
    for path, key in [('analysis/split.json', 'split_sha256'), ('analysis/pilot_results.json', 'pilot_results_sha256'),
                      ('TCGA-PANCAN-HiSeq/data.csv', 'data_sha256'), ('TCGA-PANCAN-HiSeq/labels.csv', 'labels_sha256')]:
        assert digest(ROOT / path) == manifest[key]
    assert not set(split['train_ids']).intersection(split['test_ids'])

    # The refactor moves the exact original candidate-building statements to a helper.
    original = json.loads((OUT/'original_candidate_ast.json').read_text())['ast']
    after = ast.parse((ROOT/'analysis/pilot.py').read_text())
    helper = next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name=='build_candidates')
    assert original == ast.dump(ast.Module(body=helper.body[1:-1],type_ignores=[]))
    print('HOLDOUT_ROSTER_VERIFIED')


def independent_metrics(predictions, classes):
    index = {c:i for i,c in enumerate(classes)}
    matrix = [[0]*len(classes) for _ in classes]
    for p in predictions:
        matrix[index[p['actual']]][index[p['predicted']]] += 1
    recalls, precisions, fs = [], [], []
    for i in range(len(classes)):
        tp = matrix[i][i]
        actual = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        recall = tp / actual if actual else 0
        precision = tp / predicted if predicted else 0
        f = 2*precision*recall/(precision+recall) if precision+recall else 0
        recalls.append(recall); precisions.append(precision); fs.append(f)
    correct = sum(matrix[i][i] for i in range(len(classes)))
    return matrix, correct, recalls, precisions, fs


def metrics():
    data = json.loads((OUT / 'results.json').read_text())
    manifest = json.loads((OUT / 'manifest.json').read_text())
    split = json.loads((ROOT / 'analysis/split.json').read_text())
    with (ROOT/'TCGA-PANCAN-HiSeq/labels.csv').open(newline='') as stream:
        reader = csv.reader(stream); next(reader); labels = dict(reader)
    expected_names = [c['name'] for c in manifest['candidates']] + ['majority_baseline']
    assert [r['name'] for r in data['results']] == expected_names
    assert data['test_evaluated'] is True
    assert data['n_test'] == len(split['test_ids'])
    assert data['test_counts'] == dict(Counter(labels[i] for i in split['test_ids']))
    assert data['cv_chosen_before_testing'] == manifest['cv_chosen_before_testing']
    report = (OUT/'report.md').read_text()
    for r in data['results']:
        ps = r['predictions']
        assert [p['sample_id'] for p in ps] == split['test_ids']
        assert all(p['actual'] == labels[p['sample_id']] for p in ps)
        matrix, correct, recalls, precisions, fs = independent_metrics(ps, data['classes'])
        assert r['correct'] == correct and r['incorrect'] == len(ps)-correct
        assert r['confusion_matrix'] == matrix
        assert math.isclose(r['accuracy'],correct/len(ps),abs_tol=1e-12)
        assert math.isclose(r['macro_f1'],sum(fs)/len(fs),abs_tol=1e-12)
        assert math.isclose(r['balanced_accuracy'],sum(recalls)/len(recalls),abs_tol=1e-12)
        assert r['mistakes'] == [p for p in ps if p['actual'] != p['predicted']]
        assert r['cv_selected'] == (r['name'] in manifest['cv_chosen_before_testing'].values())
        assert not r['warnings'], r['warnings']
        for i,c in enumerate(data['classes']):
            stats = r['classification_report'][c]
            assert stats['support'] == sum(matrix[i])
            for k,v in [('precision',precisions[i]),('recall',recalls[i]),('f1-score',fs[i])]:
                assert math.isclose(stats[k],v,abs_tol=1e-12)
        expected_row = f"| {r['name']} | {'yes' if r['cv_selected'] else ''} | {correct}/{len(ps)} | {100*correct/len(ps):.2f}% | {sum(fs)/len(fs):.4f} |"
        assert expected_row in report
    # Positive controls establish that errors and class imbalance affect the oracle.
    control = [{'actual':'a','predicted':'a'}, {'actual':'a','predicted':'b'}, {'actual':'b','predicted':'b'}]
    matrix, correct, recalls, precisions, fs = independent_metrics(control,['a','b'])
    assert matrix == [[1,1],[0,1]] and correct == 2
    assert recalls == [.5,1.] and precisions == [1.,.5]
    assert math.isclose(sum(fs)/2,2/3)
    print('HOLDOUT_METRICS_VERIFIED')


if __name__ == '__main__':
    {'roster': roster, 'metrics': metrics}[sys.argv[1]]()
