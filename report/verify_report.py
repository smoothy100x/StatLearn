"""Verify measured report facts, training-only diagnostics, PDF and source package."""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from sklearn.metrics import accuracy_score, f1_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def facts():
    f=read(HERE/'evidence/facts.json')
    r=read(ROOT/'analysis/course_comparison/results.json')
    s=read(ROOT/'analysis/course_comparison/selection.json')
    labels=pd.read_csv(ROOT/'TCGA-PANCAN-HiSeq/labels.csv',index_col=0)['Class']
    split=read(ROOT/'analysis/split.json')
    assert f['class_counts']==labels.value_counts().to_dict()
    assert f['train_counts']==labels.loc[split['train_ids']].value_counts().to_dict()
    assert f['test_counts']==labels.loc[split['test_ids']].value_counts().to_dict()
    assert len(f['results'])==len(r['results'])==10
    for value,original in zip(f['results'],r['results']):
        pred=[x['predicted'] for x in original['predictions']]
        truth=labels.loc[[x['sample_id'] for x in original['predictions']]].to_numpy()
        assert_allclose(value['test_accuracy'],accuracy_score(truth,pred),atol=1e-14)
        assert_allclose(value['test_macro_f1'],f1_score(truth,pred,average='macro'),atol=1e-14)
        assert value['correct']==int(np.sum(truth==pred))
        cv=next(x for x in s['candidates'] if x['spec']['id']==original['spec']['id'])
        assert_allclose(value['cv_accuracy'],np.mean([x['accuracy'] for x in cv['folds']]),atol=1e-14)
        assert f"{value['correct']}/161 & {100*value['test_accuracy']:.2f} & {value['test_macro_f1']:.4f}" in (HERE/'tables/results.tex').read_text()
    d=read(HERE/'evidence/diagnostics.json')
    assert len(d['records'])==90 and len(d['forest_prefix_curves'])==40
    assert d['training_ids']==split['train_ids'] and d['excluded_test_ids']==split['test_ids']
    for x in d['records']:
        assert set(x['fit_ids'])<=set(split['train_ids'])
        assert set(x['validation_ids'])<=set(split['train_ids'])
        assert not set(x['fit_ids'])&set(x['validation_ids'])
        assert not (set(x['fit_ids'])|set(x['validation_ids']))&set(split['test_ids'])
        assert x['training_actual']==labels.loc[x['fit_ids']].tolist()
        assert x['validation_actual']==labels.loc[x['validation_ids']].tolist()
        assert_allclose(x['training_accuracy'],accuracy_score(x['training_actual'],x['training_predicted']),atol=1e-14)
        assert_allclose(x['validation_accuracy'],accuracy_score(x['validation_actual'],x['validation_predicted']),atol=1e-14)
    for p,h in d['source_hashes'].items(): assert sha(ROOT/p)==h,p
    print('PAPER_FACTS_VERIFIED')


def figures():
    manifest=read(HERE/'evidence/figure_manifest.json')
    data=read(HERE/'evidence/figure_data.json')
    assert len(manifest)==18
    assert len({x['stem'] for x in manifest})==18
    for x in manifest:
        for key in ['pdf','png','preview']:
            if key in x: assert (HERE/x[key]).is_file(),x
        if x['kind']=='measured':
            assert x['sources'] and x['stem'] in data
    artwork=next(x for x in manifest if 'AI-generated' in x['kind'])
    assert artwork['tool']=='built-in image_gen' and artwork['not_experimental_data'] is True
    assert len((HERE/artwork['prompt']).read_text())>500
    text=(HERE/'main.tex').read_text()+(HERE/'sections/appendix.tex').read_text()
    assert 'not measured tissue imagery' in text
    assert 'synthetic' in (HERE/'sections/models.tex').read_text().lower()
    e=np.load(HERE/'evidence/exploration.npz')
    split=read(ROOT/'analysis/split.json')
    assert e['sample_ids'].tolist()==split['train_ids']
    assert not set(e['sample_ids'])&set(split['test_ids'])
    assert len(e['scores'])==640
    assert_allclose(np.cumsum(e['pca_variance'])*100,data['pca_variance']['cumulative_percent'])
    # The same checker rejects a known test observation inserted in diagnostic IDs.
    def training_only(ids):
        assert not set(ids)&set(split['test_ids'])
    caught=False
    try: training_only(split['train_ids']+[split['test_ids'][0]])
    except AssertionError: caught=True
    assert caught
    print('PAPER_FIGURES_VERIFIED')


def pdf():
    path=ROOT/'output/pdf/statistical_learning_report.pdf'
    assert sha(path)==sha(HERE/'main.pdf')
    doc=fitz.open(path)
    starts=[i for i,p in enumerate(doc) if 'APPENDIX A' in p.get_text()]
    assert len(starts)==1
    main=starts[0]
    assert 10<=main<=15,(main,len(doc))
    assert len(doc)>main
    log=(HERE/'main.log').read_text()
    assert 'Overfull' not in log
    assert not re.search(r'undefined|LaTeX Error|Emergency stop',log,re.I)
    assert 'IEEEtran' in (HERE/'main.tex').read_text()
    assert 'Classifying Five Tumor Types' in doc[0].get_text()
    assert doc.metadata['author']==''
    assert not any('??' in p.get_text() for p in doc)
    good=0
    for p in doc[:main]:
        left=right=0
        for block in p.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    if 9.8<=span['size']<=10.2:
                        if span['bbox'][0]<300: left+=len(span['text'])
                        else: right+=len(span['text'])
        if left>200 and right>200: good+=1
    assert good>=main-3,(good,main)
    (HERE/'evidence/pdf_audit.json').write_text(json.dumps({'main_pages':main,'appendix_pages':len(doc)-main,
        'total_pages':len(doc),'pages_with_two_body_columns':good,'pdf_sha256':sha(path),
        'unresolved_references':0,'overflowing_boxes':0},indent=2)+'\n')
    print('PAPER_PDF_VERIFIED',main,'main pages,',len(doc)-main,'appendix pages')


def package():
    path=ROOT/'output/statistical_learning_latex.zip'
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        required=['main.tex','references.bib','IEEEtran.cls','IEEEtran.bst','README.md','build.py',
                  'make_figures.py','analyze_for_report.py','verify_report.py','artwork_prompt.txt',
                  'sections/models.tex','sections/results.tex','sections/appendix.tex',
                  'evidence/facts.json','evidence/diagnostics.json','evidence/figure_data.json',
                  'evidence/figure_manifest.json','analysis_snapshot/course_comparison/results.json',
                  'analysis_snapshot/course_comparison/selection.json','analysis_snapshot/robustness/controls.json']
        for p in required:
            key='report/'+p
            assert key in z.namelist(),key
            assert hashlib.sha256(z.read(key)).hexdigest()==sha(HERE/p),p
        for x in read(HERE/'evidence/figure_manifest.json'):
            p=x.get('pdf',x.get('png'))
            assert 'report/'+p in z.namelist()
        assert not any(p.endswith('data.csv') for p in z.namelist())
    print('PAPER_PACKAGE_VERIFIED')


if __name__=='__main__':
    {'facts':facts,'figures':figures,'pdf':pdf,'package':package}[sys.argv[1]]()
