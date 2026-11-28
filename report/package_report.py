"""Create the editable source archive and source-provenance record."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    snapshot = HERE / 'analysis_snapshot'
    files = ['pilot.py', 'compare_course_models.py', 'finish_course_export.py',
             'verify_course_comparison.py', 'audit_robustness.py',
             'evaluate_holdout.py', 'verify_holdout.py', 'split.json',
             'pilot_results.json', 'course_comparison/plan.json',
             'course_comparison/selection.json', 'course_comparison/results.json',
             'course_comparison/export_recovery.json', 'course_comparison/training_source.py',
             'robustness/controls.json', 'robustness/data_audit.json',
             'holdout/manifest.json', 'holdout/results.json', 'holdout/original_candidate_ast.json']
    for relative in files:
        src, dst = ROOT/'analysis'/relative, snapshot/relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copy2(ROOT/'TCGA-PANCAN-HiSeq/labels.csv', HERE/'evidence/labels.csv')
    sources = ['TCGA-PANCAN-HiSeq/data.csv', 'TCGA-PANCAN-HiSeq/labels.csv',
               'analysis/split.json', 'analysis/course_comparison/plan.json',
               'analysis/course_comparison/selection.json', 'analysis/course_comparison/results.json',
               'analysis/robustness/controls.json']
    manifest = {'source_hashes': {p:sha(ROOT/p) for p in sources},
                'conceptual_artwork': {'mode':'built-in image_gen',
                    'asset':'figures/tissue_expression_concept.png', 'prompt':'artwork_prompt.txt'},
                'author_details_omitted':True, 'layout':'IEEEtran journal, 10pt, two columns',
                'test_previously_exposed':True, 'test_used_to_tune_new_diagnostics':False}
    (HERE/'evidence/report_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    output = ROOT/'output/statistical_learning_latex.zip'
    output.parent.mkdir(exist_ok=True)
    excluded = {'qa', '.mpl-cache', '.tex-cache', '.tex-config', '__pycache__'}
    suffixes = {'.log','.aux','.out','.blg','.tmp','.pk','.gf'}
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for p in sorted(HERE.rglob('*')):
            relative = p.relative_to(HERE)
            if not p.is_file() or any(part in excluded for part in relative.parts): continue
            if p.suffix in suffixes or p.name in {'main.pdf','first_build.log','mfput.log','missfont.log'}: continue
            if p.name.startswith('latex-pass') or p.name=='bibtex-pass.txt': continue
            if p.name in {'contact_sheet.png','diagnostics_progress.json'}: continue
            z.write(p,Path('report')/relative)
    print('PAPER_PACKAGE_COMPLETE',output,output.stat().st_size,'bytes')


if __name__=='__main__': main()
