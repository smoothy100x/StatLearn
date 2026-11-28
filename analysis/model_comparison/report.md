# Course classifier comparison

801 samples; 20,531 gene measurements; five tumor classes. The original saved split is retained: 640 training samples and 161 test samples.

**Test status:** this test set was evaluated in an earlier experiment. The new configurations were selected using training-only five-fold CV and frozen before this run scored test samples. These are additional comparisons on an exposed holdout, not a new independent final test. CV results are used for selection and are not nested-CV estimates.

| Model | Mean CV accuracy | Mean CV macro-F1 | Test correct | Test accuracy | Test macro-F1 | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|
| PCA + ordinary LDA | 99.84% | 0.9987 | 160/161 | 99.38% | 0.9900 | 0.00 |
| Regularized LDA | 99.84% | 0.9987 | 161/161 | 100.00% | 1.0000 | 0.25 |
| PCA + QDA | 99.84% | 0.9987 | 160/161 | 99.38% | 0.9900 | 0.00 |
| PCA + regularized QDA | 99.84% | 0.9987 | 160/161 | 99.38% | 0.9900 | 0.00 |
| k-nearest neighbors | 99.84% | 0.9987 | 158/161 | 98.14% | 0.9823 | 0.07 |
| Kernel density classifier | 99.84% | 0.9987 | 157/161 | 97.52% | 0.9694 | 0.00 |
| Classification tree | 97.81% | 0.9764 | 159/161 | 98.76% | 0.9831 | 3.10 |
| Bagged classification trees | 99.38% | 0.9934 | 160/161 | 99.38% | 0.9947 | 29.24 |
| Random forest | 99.69% | 0.9974 | 160/161 | 99.38% | 0.9947 | 1.17 |
| Majority baseline | 37.50% | 0.1091 | 60/161 | 37.27% | 0.1086 | 0.00 |

## Selection and preprocessing

Each family is selected by highest mean training-CV macro-F1, then mean accuracy. Exact ties retain the first declared candidate. The folds are StratifiedKFold(5, shuffle=True, random_state=2026), matching the earlier pilot. Fold predictions, candidate grids and fit/evaluation sample IDs are saved.

Within each fitting fold, remove constant genes with VarianceThreshold(0). Scale genes to zero mean and unit variance for discriminant analysis, kNN and KDE. Trees use filtered expression values without scaling or PCA. No ANOVA selection, label-informed feature filtering, extra log transform or oversampling is used.

PCA is fitted only to the fitting fold, without whitening. One deterministic randomized 100-component basis (seed 42, four power iterations, ten oversamples) supplies nested prefixes for all PCA candidates. Both fitting and evaluation data use PCA.transform. This sharing avoids repeated calculation without sharing information across folds. QDA dimensions stay below every fitting class size.

LDA and QDA use the maximum-likelihood covariance denominators in Week 8: n for pooled within-class covariance and n_k for a class covariance. Ordinary LDA has lambda=0, and is distinct from regularized LDA. Regularized LDA and QDA add lambda I as in Week 9. Regularized LDA uses the existing Woodbury implementation on all scaled, nonconstant genes; QDA variants use PCA.

kNN uses Euclidean distances and uniform neighbor votes. KDA here means a kernel density classifier: one Gaussian KDE per class, empirical class priors and the largest log-prior-plus-log-density. Its bandwidth is shared across classes and selected by classification CV.

Classification trees use Gini impurity, and CV chooses leaf size and cost-complexity pruning penalty (including zero). Bagging uses 100 bootstrap trees with every feature considered at each split; random forest uses 300 bootstrap trees with sqrt(p) features considered per split. Both ensembles use literal hard majority voting, matching Week 6; alphabetical class order resolves ties. No depth limits or pruning are applied to ensemble trees.

**Implementation distinction from the earlier forest:** historical results used sklearn probability averaging. The course comparison uses hard majority voting, so its forest is explicitly labeled as a separate implementation. The old artifacts remain intact. Ensemble sizes differ and were fixed for computational budget; this is a classifier comparison, not a controlled experiment isolating feature randomness.

## Selected configurations

- **PCA + ordinary LDA**: representation `pca20`; parameters `{"lam": 0.0, "pooled": true}`.
- **Regularized LDA**: representation `scaled_genes`; parameters `{"lam": 0.1}`.
- **PCA + QDA**: representation `pca10`; parameters `{"lam": 0.0, "pooled": false}`.
- **PCA + regularized QDA**: representation `pca10`; parameters `{"lam": 0.1, "pooled": false}`.
- **k-nearest neighbors**: representation `scaled_genes`; parameters `{"n_neighbors": 3}`.
- **Kernel density classifier**: representation `pca20`; parameters `{"bandwidth": 10.0}`.
- **Classification tree**: representation `raw_genes`; parameters `{"ccp_alpha": 0.0, "min_samples_leaf": 1}`.
- **Bagged classification trees**: representation `raw_genes`; parameters `{"max_features": null, "min_samples_leaf": 1, "n_estimators": 100}`.
- **Random forest**: representation `raw_genes`; parameters `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300}`.
- **Majority baseline**: representation `raw_genes`; parameters `{}`.

## Test errors and class recall

### PCA + ordinary LDA

Recall: BRCA 100.00%, COAD 93.75%, KIRC 100.00%, LUAD 100.00%, PRAD 100.00%.

Errors: sample_798: COAD -> LUAD.

### Regularized LDA

Recall: BRCA 100.00%, COAD 100.00%, KIRC 100.00%, LUAD 100.00%, PRAD 100.00%.

Errors: None.

### PCA + QDA

Recall: BRCA 100.00%, COAD 93.75%, KIRC 100.00%, LUAD 100.00%, PRAD 100.00%.

Errors: sample_798: COAD -> LUAD.

### PCA + regularized QDA

Recall: BRCA 100.00%, COAD 93.75%, KIRC 100.00%, LUAD 100.00%, PRAD 100.00%.

Errors: sample_798: COAD -> LUAD.

### k-nearest neighbors

Recall: BRCA 100.00%, COAD 100.00%, KIRC 96.67%, LUAD 92.86%, PRAD 100.00%.

Errors: sample_516: KIRC -> PRAD; sample_129: LUAD -> BRCA; sample_320: LUAD -> BRCA.

### Kernel density classifier

Recall: BRCA 100.00%, COAD 93.75%, KIRC 100.00%, LUAD 89.29%, PRAD 100.00%.

Errors: sample_798: COAD -> LUAD; sample_129: LUAD -> BRCA; sample_320: LUAD -> BRCA; sample_344: LUAD -> COAD.

### Classification tree

Recall: BRCA 100.00%, COAD 93.75%, KIRC 100.00%, LUAD 96.43%, PRAD 100.00%.

Errors: sample_510: COAD -> LUAD; sample_190: LUAD -> KIRC.

### Bagged classification trees

Recall: BRCA 100.00%, COAD 100.00%, KIRC 100.00%, LUAD 96.43%, PRAD 100.00%.

Errors: sample_507: LUAD -> BRCA.

### Random forest

Recall: BRCA 100.00%, COAD 100.00%, KIRC 100.00%, LUAD 96.43%, PRAD 100.00%.

Errors: sample_129: LUAD -> BRCA.

### Majority baseline

Recall: BRCA 100.00%, COAD 0.00%, KIRC 0.00%, LUAD 0.00%, PRAD 0.00%.

Errors: sample_516: KIRC -> BRCA; sample_141: PRAD -> BRCA; sample_274: KIRC -> BRCA; sample_523: KIRC -> BRCA; sample_469: KIRC -> BRCA; sample_104: LUAD -> BRCA; sample_562: LUAD -> BRCA; sample_57: COAD -> BRCA; sample_534: KIRC -> BRCA; sample_106: LUAD -> BRCA; sample_376: KIRC -> BRCA; sample_773: LUAD -> BRCA; sample_21: KIRC -> BRCA; sample_517: PRAD -> BRCA; sample_592: KIRC -> BRCA; sample_634: COAD -> BRCA; sample_244: LUAD -> BRCA; sample_774: KIRC -> BRCA; sample_357: KIRC -> BRCA; sample_798: COAD -> BRCA; sample_587: PRAD -> BRCA; sample_558: LUAD -> BRCA; sample_120: LUAD -> BRCA; sample_797: LUAD -> BRCA; sample_707: PRAD -> BRCA; sample_507: LUAD -> BRCA; sample_129: LUAD -> BRCA; sample_332: KIRC -> BRCA; sample_635: LUAD -> BRCA; sample_660: PRAD -> BRCA; sample_366: KIRC -> BRCA; sample_289: KIRC -> BRCA; sample_643: KIRC -> BRCA; sample_348: PRAD -> BRCA; sample_269: KIRC -> BRCA; sample_732: COAD -> BRCA; sample_670: COAD -> BRCA; sample_552: KIRC -> BRCA; sample_607: COAD -> BRCA; sample_433: PRAD -> BRCA; sample_160: PRAD -> BRCA; sample_149: LUAD -> BRCA; sample_698: KIRC -> BRCA; sample_682: LUAD -> BRCA; sample_529: KIRC -> BRCA; sample_736: KIRC -> BRCA; sample_321: COAD -> BRCA; sample_126: PRAD -> BRCA; sample_315: PRAD -> BRCA; sample_684: PRAD -> BRCA; sample_260: COAD -> BRCA; sample_543: LUAD -> BRCA; sample_125: PRAD -> BRCA; sample_338: PRAD -> BRCA; sample_288: KIRC -> BRCA; sample_778: LUAD -> BRCA; sample_754: PRAD -> BRCA; sample_192: LUAD -> BRCA; sample_24: KIRC -> BRCA; sample_717: PRAD -> BRCA; sample_577: LUAD -> BRCA; sample_683: KIRC -> BRCA; sample_584: PRAD -> BRCA; sample_591: KIRC -> BRCA; sample_776: LUAD -> BRCA; sample_625: LUAD -> BRCA; sample_207: PRAD -> BRCA; sample_36: KIRC -> BRCA; sample_316: KIRC -> BRCA; sample_434: LUAD -> BRCA; sample_263: COAD -> BRCA; sample_343: LUAD -> BRCA; sample_761: LUAD -> BRCA; sample_320: LUAD -> BRCA; sample_487: LUAD -> BRCA; sample_53: PRAD -> BRCA; sample_70: KIRC -> BRCA; sample_339: COAD -> BRCA; sample_246: KIRC -> BRCA; sample_19: PRAD -> BRCA; sample_478: PRAD -> BRCA; sample_600: PRAD -> BRCA; sample_510: COAD -> BRCA; sample_78: PRAD -> BRCA; sample_168: LUAD -> BRCA; sample_249: COAD -> BRCA; sample_686: PRAD -> BRCA; sample_319: KIRC -> BRCA; sample_525: PRAD -> BRCA; sample_81: PRAD -> BRCA; sample_354: COAD -> BRCA; sample_503: COAD -> BRCA; sample_481: LUAD -> BRCA; sample_411: PRAD -> BRCA; sample_382: COAD -> BRCA; sample_190: LUAD -> BRCA; sample_555: KIRC -> BRCA; sample_179: KIRC -> BRCA; sample_254: PRAD -> BRCA; sample_344: LUAD -> BRCA; sample_652: COAD -> BRCA.

## Course references

- PCA: notes/W01_L02.pdf, PDF page 3.
- LDA and QDA, including multiclass rules and MLE covariance: notes/W08.pdf, PDF pages 6-8.
- Covariance + lambda I regularization: notes/W09.pdf, PDF pages 2-3.
- Classification trees and pruning: notes/W05.pdf.
- Bootstrap aggregation, random feature subsets and classification voting: notes/W06.pdf, PDF pages 5-7.
- Kernel density classification and kNN: notes/W10.pdf.

## Computation and interpretation

Compute environment: {"cuda_available": false, "cuda_build": "12.8", "executable": "/home/benfox/.pyenv/versions/3.12.12/bin/python3", "jobs_ensemble": 8, "numpy": "2.4.4", "nvidia_smi_exit": 9, "python": "3.12.12", "scipy": "1.16.3", "sklearn": "1.7.2", "threads_blas": 4, "torch": "2.8.0+cu128"}.

Total recorded run time: 556.17 seconds. Shared final preprocessing: 0.77 seconds. The table gives estimator fit time after shared preprocessing; these timings are not isolated hardware benchmarks.

CPU was used because this session cannot initialize CUDA. The system identifies an RTX 3050 Laptop GPU and an NVIDIA driver, but no /dev/nvidia* devices are exposed to this terminal. No driver changes were attempted.

One test error changes accuracy by 100/161 = approximately 0.62 percentage points. Macro-F1 gives each class equal weight. Near-perfect scores describe this collection and split; missing patient/batch metadata and the absence of an external cohort limit generalization claims. This is tumor-type classification, not cancer-versus-healthy detection.

## Reproduce and verify

Run `python3 analysis/compare_course_models.py` only in a fresh output directory or after explicitly archiving the existing course_comparison artifacts; it refuses to overwrite a completed evaluation. Historical pilot and holdout artifacts are not modified.

Read-only verification: `python3 analysis/verify_course_comparison.py design`, `python3 analysis/verify_course_comparison.py metrics`, and `python3 analysis/verify_course_comparison.py report`. Full predictions, confusion matrices, per-class precision/recall/F1, warnings, source hashes, selection and model configurations are saved as JSON.

Export recovery: the first run finished all models but could not serialize NumPy integer tree metadata. Only those two metadata casts were corrected. The original source and five-fold results were retained, and final fits were repeated using exactly the frozen selection. See export_recovery.json. The reported total includes time between initial planning and recovery completion.
