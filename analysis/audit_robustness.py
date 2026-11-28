"""Fixed-model sanity checks; never tune a model or replace the exposed test split."""
import hashlib
import json
import math
import sys
import warnings
from pathlib import Path

from pilot import ROOT, build_candidates, RidgeLDA
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

OUT = ROOT / 'analysis/robustness'


class ShiftedCovariance(BaseEstimator):
    """The lecture's S + lambda I, using an independently computed dense S."""
    def __init__(self, lam=1):
        self.lam = lam

    def fit(self, X, y=None):
        centered = X - X.mean(axis=0)
        self.covariance_ = centered.T @ centered / len(X) + self.lam * np.eye(X.shape[1])
        return self


def load():
    data = pd.read_csv(ROOT/'TCGA-PANCAN-HiSeq/data.csv',index_col=0)
    labels = pd.read_csv(ROOT/'TCGA-PANCAN-HiSeq/labels.csv',index_col=0)['Class']
    split = json.loads((ROOT/'analysis/split.json').read_text())
    return data, labels, split


def verify_data():
    from verify_holdout import roster, metrics
    roster(); metrics()
    data, labels, split = load()
    assert data.index.is_unique and labels.index.is_unique
    assert set(data.index)==set(labels.index)==set(split['train_ids'])|set(split['test_ids'])
    assert len(set(split['train_ids'])&set(split['test_ids']))==0
    assert all(c.startswith('gene_') for c in data.columns)
    assert len(data.columns)==len(set(data.columns))
    X=data.to_numpy(dtype=np.float64)
    assert np.isfinite(X).all()
    row_hashes = {sid:hashlib.sha256(row.tobytes()).hexdigest() for sid,row in zip(data.index,X)}
    train_hashes={row_hashes[sid] for sid in split['train_ids']}
    test_hashes={row_hashes[sid] for sid in split['test_ids']}
    assert not train_hashes.intersection(test_hashes)
    evidence = {'training_ids':len(split['train_ids']), 'test_ids':len(split['test_ids']),
                'overlapping_ids':0,'exact_duplicate_expression_vectors_across_split':0,
                'gene_columns_only':True,'finite_measurements_only':True,
                'existing_holdout_source_labels_and_metrics_reconciled':True,
                'limitation':'Only exact duplicate vectors can be ruled out here. Patient, donor, hospital and batch metadata are unavailable; correlated samples or technical confounding cannot be excluded.'}
    (OUT/'data_audit.json').write_text(json.dumps(evidence,indent=2))
    print('ROBUSTNESS_DATA_VERIFIED')


def score(name, truth, prediction, classes, **extra):
    return {'name':name,'correct':int(np.sum(truth==prediction)),'n_validation':len(truth),
            'accuracy':accuracy_score(truth,prediction),'balanced_accuracy':balanced_accuracy_score(truth,prediction),
            'confusion_matrix':confusion_matrix(truth,prediction,labels=classes).tolist(),**extra}


def run():
    data, labels, split=load()
    X=data.loc[split['train_ids']].to_numpy(dtype=np.float64)
    y=labels.loc[split['train_ids']].to_numpy()
    classes=sorted(np.unique(y).tolist())
    roster={name:model for name,_,model in build_candidates()}
    frozen=['linear_svm_all_C0.01','regularized_lda_all_lambda0.1','random_forest_leaf1']
    # The exact same fixed 512/128 partition is used for all true/shuffled comparisons.
    fit,val=next(StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=707).split(X,y))
    results={'design':'Fixed models; all new controls and repeated validations use only the original 640 training samples. Original test scores are not retuned.',
             'classes':classes,'fixed_models':frozen,'true_label_control':[], 'shuffled_training_label_controls':[],
             'course_model_repeated_validation':[], 'implementation_checks':{},
             'permutation_note':'Five shuffled-training-label negative controls per model; these are sanity checks, not a formal permutation p-value test.'}
    all_warnings=[]
    with threadpool_limits(limits=4),warnings.catch_warnings(record=True) as caught:
        for name in frozen:
            model=clone(roster[name]).fit(X[fit],y[fit])
            pred=model.predict(X[val])
            record=score(name,y[val],pred,classes)
            results['true_label_control'].append(record)
            print(name,'true labels:',round(record['accuracy']*100,2),flush=True)
            for seed in range(5):
                shuffled=np.random.default_rng(4000+seed).permutation(y[fit])
                assert np.array_equal(np.sort(shuffled),np.sort(y[fit]))
                model=clone(roster[name]).fit(X[fit],shuffled)
                pred=model.predict(X[val])
                record=score(name,y[val],pred,classes,seed=seed,changed_training_labels=int(np.sum(shuffled!=y[fit])))
                results['shuffled_training_label_controls'].append(record)
            null=[r['accuracy'] for r in results['shuffled_training_label_controls'] if r['name']==name]
            print(name,'shuffled labels mean:',round(np.mean(null)*100,2),'range:',round(min(null)*100,2),round(max(null)*100,2),flush=True)
        repeat_splits=list(StratifiedShuffleSplit(n_splits=10,test_size=.2,random_state=20261105).split(X,y))
        for name in frozen[1:]:
            for repeat,(fit,val) in enumerate(repeat_splits):
                model=clone(roster[name]).fit(X[fit],y[fit])
                pred=model.predict(X[val])
                record=score(name,y[val],pred,classes,repeat=repeat)
                results['course_model_repeated_validation'].append(record)
            values=[r['accuracy'] for r in results['course_model_repeated_validation'] if r['name']==name]
            print(name,'10 training validation splits mean:',round(np.mean(values)*100,3),'range:',round(min(values)*100,3),round(max(values)*100,3),flush=True)

        # Independently check the custom LDA against sklearn's classifier and dense covariance.
        rng=np.random.default_rng(88)
        synthetic=rng.normal(size=(30,55))
        sy=np.repeat(['a','b','c'],10)
        sq=rng.normal(size=(17,55))
        ours=RidgeLDA(lam=.1).fit(synthetic,sy)
        reference=LinearDiscriminantAnalysis(solver='lsqr',covariance_estimator=ShiftedCovariance(.1)).fit(synthetic,sy)
        np.testing.assert_allclose(ours.coef_,reference.coef_,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(ours.intercept_,reference.intercept_,rtol=1e-10,atol=1e-10)
        assert np.array_equal(ours.predict(sq),reference.predict(sq))
        results['implementation_checks']['high_dimensional_synthetic_matches_sklearn']=True

        # Reproduce an already-exposed PCA-LDA result, without choosing new settings.
        pca_model=clone(roster['PCA20_regularized_lda_lambda1'])
        prep=clone(pca_model[:-1])
        Z=prep.fit_transform(X,y)
        old_test=prep.transform(data.loc[split['test_ids']].to_numpy(dtype=np.float64))
        ref=LinearDiscriminantAnalysis(solver='lsqr',covariance_estimator=ShiftedCovariance(1)).fit(Z,y)
        refpred=ref.predict(old_test)
        stored=json.loads((ROOT/'analysis/holdout/results.json').read_text())
        original=next(r for r in stored['results'] if r['name']=='PCA20_regularized_lda_lambda1')
        assert refpred.tolist()==[p['predicted'] for p in original['predictions']]
        results['implementation_checks']['real_data_pca_lda_matches_independent_sklearn']=True
        results['implementation_checks']['independent_reference_correct']=sum(p['actual']==pr for p,pr in zip(original['predictions'],refpred.tolist()))
        all_warnings.extend(str(w.message) for w in caught)
    results['warnings']=all_warnings
    (OUT/'controls.json').write_text(json.dumps(results,indent=2))
    print('CONTROLS_SAVED',flush=True)


def verify_controls():
    r=json.loads((OUT/'controls.json').read_text())
    assert len(r['true_label_control'])==3
    assert len(r['shuffled_training_label_controls'])==15
    assert len(r['course_model_repeated_validation'])==20
    assert not r['warnings'],r['warnings']
    for row in r['true_label_control']+r['shuffled_training_label_controls']+r['course_model_repeated_validation']:
        M=np.array(row['confusion_matrix'])
        assert M.sum()==row['n_validation']
        assert M.trace()==row['correct']
        assert math.isclose(M.trace()/M.sum(),row['accuracy'],abs_tol=1e-12)
        assert math.isclose(np.mean(M.diagonal()/M.sum(axis=1)),row['balanced_accuracy'],abs_tol=1e-12)
    for name in r['fixed_models']:
        real=next(row['accuracy'] for row in r['true_label_control'] if row['name']==name)
        null=[row['accuracy'] for row in r['shuffled_training_label_controls'] if row['name']==name]
        assert len(null)==5
        assert all(row['changed_training_labels']>0 for row in r['shuffled_training_label_controls'] if row['name']==name)
        # This gate fails and demands investigation if destroying labels leaves a high score.
        assert max(null)<real-.2,(name,real,null)
        print(name,'real',round(real,5),'shuffled mean',round(float(np.mean(null)),5))
    assert r['implementation_checks']['high_dimensional_synthetic_matches_sklearn'] is True
    assert r['implementation_checks']['real_data_pca_lda_matches_independent_sklearn'] is True
    print('ROBUSTNESS_CONTROLS_VERIFIED')


if __name__=='__main__':
    {'run':run,'verify-data':verify_data,'verify-controls':verify_controls}[sys.argv[1]]()
