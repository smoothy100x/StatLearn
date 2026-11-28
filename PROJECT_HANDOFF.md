# Project handoff: completed course classifier comparison

Last updated: 2026-11-05. Read this file first when resuming after chat compaction.

## Current scope and decisions

The user is completing a Statistical Learning project using the UCI gene expression cancer RNA-Seq dataset. The assignment requires explaining the data and preprocessing, applying course methods, comparing models, and reporting performance on held-out data. Going beyond the course is optional only if needed.

The user wants a course-only classifier comparison. All nine agreed classifier families plus a majority baseline have now been implemented, selected using training-only five-fold CV, and evaluated on the original 161-sample holdout. The latest complete comparison is in analysis/course_comparison/report.md. Historical 17-configuration pilot and holdout artifacts remain intact.

**Current test status: the 161-sample holdout HAS been evaluated.** It is no longer unseen. Do not select further hyperparameters or new models using those test scores. Historical files such as `analysis/pilot_results.json`, `analysis/audit.json`, `analysis/split.json` and `analysis/recommendation.md` contain statements that the test set was untouched during the earlier pilot. Those statements describe the earlier stage; `analysis/holdout/results.json` records the completed test evaluation.

## Completed LaTeX research report

The user requested IEEE-style two-column formatting, 10-15 main pages with optional extra appendices, substantial graphics, all nine course models, and a custom image-generated concept illustration. Author details are intentionally omitted. The completed document has 13 main pages plus 2 appendix pages, 18 figures, equations and 14 numbered references.

- Final PDF: output/pdf/statistical_learning_report.pdf.
- Editable source archive: output/statistical_learning_latex.zip.
- Source entry point: report/main.tex; additional text is under report/sections/.
- Build: python3 report/build.py. Project-local Times/Courier/Helvetica resources and IEEEtran are included; no system font installation was needed.
- New report-only diagnostics: report/evidence/diagnostics.json. Fixed selected RDA, kNN and forest configurations were evaluated at fitting sizes 51, 102, 204, 307, 409, 512 across five original training folds. All 90 fits exclude the original test set. Forest prefixes use 1, 5, 10, 25, 50, 100, 200, 300 trees from the full-size fitted forests.
- Report facts, exploration arrays, numeric figure inputs, figure manifest and PDF audit are in report/evidence/.
- Custom artwork: report/figures/tissue_expression_concept.png, generated using built-in image_gen; exact prompt: report/artwork_prompt.txt. The caption distinguishes illustration from measured data.
- PDF/source verification: python3 report/verify_report.py facts; figures; pdf; package. Final rendered pages are in report/qa/.
- All tables derive from saved predictions. No model settings or test results were changed during report preparation. The paper discloses prior test exposure, non-nested selection, unavailable patient/batch metadata, finite-test uncertainty, and the historical probability-average forest used only in auxiliary controls.

## Latest completed course comparison (2026-11-05)

All candidates use the exact saved 640/161 split. Five-fold training CV (seed 2026) selects each family by mean macro-F1, then accuracy, then original candidate order. The test set was already exposed during prior work; it was not used to choose the new settings. This is additional evaluation on the same holdout, not a fresh independent test.

| Model | Test correct | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| PCA + ordinary LDA | 160/161 | 99.38% | 0.9900 |
| Regularized LDA | 161/161 | 100.00% | 1.0000 |
| PCA + QDA | 160/161 | 99.38% | 0.9900 |
| PCA + regularized QDA | 160/161 | 99.38% | 0.9900 |
| k-nearest neighbors | 158/161 | 98.14% | 0.9823 |
| Kernel density classifier | 157/161 | 97.52% | 0.9694 |
| Classification tree | 159/161 | 98.76% | 0.9831 |
| Bagged classification trees | 160/161 | 99.38% | 0.9947 |
| Random forest | 160/161 | 99.38% | 0.9947 |
| Majority baseline | 60/161 | 37.27% | 0.1086 |

Selected configurations:

- PCA + ordinary LDA: pca20, {"lam": 0.0, "pooled": true}; mean CV accuracy 99.84375%.
- Regularized LDA: scaled_genes, {"lam": 0.1}; mean CV accuracy 99.84375%.
- PCA + QDA: pca10, {"lam": 0.0, "pooled": false}; mean CV accuracy 99.84375%.
- PCA + regularized QDA: pca10, {"lam": 0.1, "pooled": false}; mean CV accuracy 99.84375%.
- k-nearest neighbors: scaled_genes, {"n_neighbors": 3}; mean CV accuracy 99.84375%.
- Kernel density classifier: pca20, {"bandwidth": 10.0}; mean CV accuracy 99.84375%.
- Classification tree: raw_genes, {"ccp_alpha": 0.0, "min_samples_leaf": 1}; mean CV accuracy 97.81250%.
- Bagged classification trees: raw_genes, {"max_features": null, "min_samples_leaf": 1, "n_estimators": 100}; mean CV accuracy 99.37500%.
- Random forest: raw_genes, {"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300}; mean CV accuracy 99.68750%.
- Majority baseline: raw_genes, {}; mean CV accuracy 37.50000%.

Ordinary PCA + LDA is now genuinely evaluated: MLE pooled covariance with lambda=0 after PCA20. Do not confuse it with the historical PCA + regularized LDA variants. QDA and regularized QDA use PCA10; the kernel density classifier uses PCA20 and Gaussian bandwidth 10. kNN selects k=3 on all scaled, filtered genes. The classification tree CV selects pruning penalty zero (an unpruned tree).

The new bagging and random forest use literal hard majority voting, matching the Week 6 description. Bagging uses 100 bootstrap trees and all features at each split; random forest uses 300 trees and sqrt(p) features per split. Both select minimum leaf size 1. The old sklearn forest used probability averaging; keep these implementation records distinct. Their selected hard-vote and probability-average predictions agree on this test set.

New artifacts:

- analysis/compare_course_models.py: complete course models, fixed grids, fold-only preprocessing and CV/final evaluation driver.
- analysis/course_comparison/plan.json: grids, sample assignments, source hashes and environment recorded before CV.
- analysis/course_comparison/selection.json: all 82 candidate configurations, complete five-fold predictions/metrics and frozen choices.
- analysis/course_comparison/results.json: selected-model test predictions, class metrics, confusion matrices, errors and timings.
- analysis/course_comparison/summary.csv: compact numeric comparison.
- analysis/course_comparison/report.md: readable methodology, measured comparisons, selected settings, errors and limitations.
- analysis/verify_course_comparison.py: independent source-label/metric checks, split/selection checks, Gaussian/KDE references and evaluation-data canary.
- analysis/course_comparison/training_source.py and export_recovery.json: provenance of the export correction. The original run completed all predictions but NumPy int64 tree depth/leaf metadata prevented JSON serialization. Only two int conversions were added to the runner. analysis/finish_course_export.py repeated final fits from the unchanged frozen selection; CV was not repeated and parameters were not changed.

Read-only checks: python3 analysis/verify_course_comparison.py design; python3 analysis/verify_course_comparison.py metrics; python3 analysis/verify_course_comparison.py report. The complete driver refuses to overwrite an existing plan/results. No fitted model binaries were saved.

GPU recheck: this terminal runs on host TUF-A15 with /home/benfox/.pyenv/versions/3.12.12/bin/python3. /proc/driver/nvidia records an RTX 3050 Laptop GPU and driver 580.178.04, and PyTorch is built for CUDA 12.8. However, this session exposes no /dev/nvidia* nodes; nvidia-smi fails and CUDA reports zero devices. Parallel CPU execution was used. No driver or device changes were attempted.

## Dataset and preprocessing

- Source: https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq
- Local features: `TCGA-PANCAN-HiSeq/data.csv`.
- Local labels: `TCGA-PANCAN-HiSeq/labels.csv`.
- 801 samples, 20,531 numeric gene-expression features, five tumor classes.
- Full-data class counts: BRCA 300, KIRC 146, LUAD 141, PRAD 136, COAD 78.
- Both files are loaded with `pd.read_csv(..., index_col=0)`. The first column contains sample IDs.
- Check unique IDs and matching sample sets; align labels using `labels.loc[data.index, 'Class']`.
- IDs are indices only. The predictor matrix contains gene columns only; the target class is not a predictor.
- No missing or nonfinite measurements, and no exactly duplicated sample vectors were found.
- Global descriptive count: 267 constant genes across all 801 samples. This is NOT the count used to prefilter every fold.
- Each pipeline learns `VarianceThreshold(threshold=0.0)` from its own fitting data. Fitting on all 640 training samples removes 277 constant genes, leaving 20,254 predictors. Counts can differ inside CV folds.
- LDA then uses `StandardScaler()` fitted on the fitting data. Random forest uses no standardization.
- The main LDA and forest pipelines use no PCA, no ANOVA selection, no imputation, no oversampling, and no extra log transform.
- The supplied measurements are floating point; the exact original normalization is not established from the UCI page. Do not blindly treat them as raw read counts or apply another log transform.
- Gene names are placeholders (`gene_0`, etc.); do not claim biological gene identities without a verified mapping.

## Exact splitting and selection procedure

1. Original split: `train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)`.
2. It produced 640 training samples and 161 reserved test samples. Exact IDs and order are saved in `analysis/split.json`; use that file rather than making a different split.
3. Training-only pilot: `StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)` on the 640 training samples. Each fold fits 512 samples and validates on 128.
4. Every filter, scaler, PCA transform (where applicable), and model is fitted inside its training fold.
5. The initial pilot was ONE five-fold run, not repeated or nested CV. Its scores are exploratory candidate-selection results.
6. One primary configuration per model family was selected before final testing by highest mean training-CV macro-F1, then mean accuracy, with ties resolved by the original candidate order.
7. Regularized LDA primary choice: `regularized_lda_all_lambda0.1`. Random forest primary choice: `random_forest_leaf1`. Both choices were CV ties resolved by roster order; they were not picked because of their test scores.
8. All 17 previously declared configurations, plus a majority baseline, were subsequently fitted on all 640 training samples and scored on the same saved 161 test samples at the user's explicit request. No settings were changed after viewing test scores.
9. `analysis/holdout/manifest.json` records the configurations, pre-test CV choices and source-data/split hashes.

Test class counts: BRCA 60, COAD 16, KIRC 30, LUAD 28, PRAD 27. Confusion-matrix class order is **BRCA, COAD, KIRC, LUAD, PRAD**.

## Regularized LDA: statistical model

Course basis: `notes/W09.pdf`, PDF page 2, gives pooled covariance regularization `S + lambda I`, with lambda chosen using CV. Multiclass LDA is developed in `notes/W08.pdf`. This implementation uses that identity-shift regularization, not automatic Ledoit-Wolf shrinkage.

All formulas below use the training-standardized, nonconstant features. For class k, estimate mean `mu_k` and prior `pi_k = n_k / n`. The pooled maximum-likelihood within-class covariance is:

```text
S = (1/n) * sum_i (x_i - mu_class(i)) (x_i - mu_class(i))^T
A = S + lambda * I
w_k = A^(-1) mu_k
b_k = -0.5 * mu_k^T w_k + log(pi_k)
predicted class = argmax_k (x^T w_k + b_k)
```

The covariance uses denominator **n**, not n minus the number of classes. Priors are empirical training frequencies, not artificially equal. `lambda > 0` makes the covariance invertible even when the number of predictors exceeds the number of samples.

A full covariance in approximately 20,000 dimensions is expensive. The implementation uses the Woodbury identity to compute the same estimator in sample space. If `R` has rows `(x_i - mu_class(i))/sqrt(n)`, then `S = R.T @ R`, and:

```text
A^(-1) mu = (mu - R.T @ solve(R @ R.T + lambda * I_n, R @ mu)) / lambda
```

The largest solve for the final fit is 640 by 640. This is a computational reformulation of the lecture estimator, not a different predictive method. No explicit large covariance inverse is formed.

## Regularized LDA: exact implementation

Source: `RidgeLDA` and `build_candidates()` in `analysis/pilot.py`. The following class is copied from the current implementation. Its imports are NumPy, `scipy.linalg.solve`, and scikit-learn `BaseEstimator` / `ClassifierMixin`.

```python
class RidgeLDA(ClassifierMixin, BaseEstimator):
    """Week 9 covariance S + lambda I, solved in sample space for p >> n."""
    def __init__(self, lam=1.0):
        self.lam = lam

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.classes_, yi, counts = np.unique(y, return_inverse=True, return_counts=True)
        means = np.array([X[yi == j].mean(0) for j in range(len(counts))])
        # MLE pooled within-class covariance as in W09: S = R.T R / n.
        R = (X - means[yi]) / np.sqrt(len(X))
        gram = R @ R.T
        gram.flat[::len(X) + 1] += self.lam
        # Woodbury is an algebraic implementation of the lecture's exact estimator.
        self.coef_ = ((means.T - R.T @ solve(gram, R @ means.T, assume_a='pos')) / self.lam).T
        self.intercept_ = -0.5 * (means * self.coef_).sum(1) + np.log(counts / counts.sum())
        return self

    def predict(self, X):
        return self.classes_[np.argmax(X @ self.coef_.T + self.intercept_, axis=1)]
```

Primary pipeline:

```python
make_pipeline(
    VarianceThreshold(threshold=0.0),
    StandardScaler(),
    RidgeLDA(lam=0.1),
)
```

The tested lambda grid was `[0.1, 1, 10, 100]`. All four tied in the initial training CV. The estimator implements `fit` and `predict`; it does not implement calibrated probability estimation.

## Random forest: exact implementation

Course basis: `notes/W06.pdf`, PDF pages 6-7; classification trees and pruning are covered in `notes/W05.pdf`.

Primary pipeline, with important defaults made explicit:

```python
make_pipeline(
    VarianceThreshold(threshold=0.0),
    RandomForestClassifier(
        n_estimators=300,
        criterion='gini',
        max_features='sqrt',
        bootstrap=True,
        max_samples=None,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight=None,
        ccp_alpha=0.0,
        random_state=42,
        n_jobs=4,
    ),
)
```

Each tree uses a bootstrap sample of the fitting data. Random feature subsets are considered at splits. Trees were not depth-limited or pruned. The alternative tested setting was `min_samples_leaf=3`; all other settings stayed the same. Both leaf settings tied on the initial CV accuracy and macro-F1, so leaf size 1 was selected by the declared tie rule.

Implementation detail verified against the installed scikit-learn source: `RandomForestClassifier.predict` chooses the class with the highest **mean per-tree class probability**. Week 6 describes voting; the library implementation uses probability-weighted voting. If an instructor requires literal hard majority voting, document that as a separate variant rather than relabeling these existing results.

No PCA or scaling is used in this forest pipeline. OOB scoring was disabled. Full estimator defaults are preserved in `analysis/holdout/manifest.json`.

## Measured model results

CV columns refer to the initial five-fold run on the 640 training samples. Test columns refer to the reserved 161 samples after refitting on all 640. Macro-F1 values are on the 0-1 scale.

| Configuration | Mean CV accuracy | Mean CV macro-F1 | Test correct | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|---:|
| `regularized_lda_all_lambda0.1` | 99.84375% | 0.99869874 | 161/161 | 100.00000% | 1.00000000 |
| `regularized_lda_all_lambda1` | 99.84375% | 0.99869874 | 161/161 | 100.00000% | 1.00000000 |
| `regularized_lda_all_lambda10` | 99.84375% | 0.99869874 | 160/161 | 99.37888% | 0.99003962 |
| `regularized_lda_all_lambda100` | 99.84375% | 0.99869874 | 159/161 | 98.75776% | 0.98475264 |
| `random_forest_leaf1` | 99.68750% | 0.99735614 | 160/161 | 99.37888% | 0.99471074 |
| `random_forest_leaf3` | 99.68750% | 0.99735614 | 159/161 | 98.75776% | 0.98931390 |

Primary LDA (`lambda=0.1`): 161/161 correct, macro-F1 1.0, balanced accuracy 1.0, no errors. Each class has precision, recall and F1 equal to 1.0 on this test set.

Primary forest (`min_samples_leaf=1`): 160/161 correct, macro-F1 0.994710743802, balanced accuracy 0.992857142857. Its sole error was **sample_129: actual LUAD, predicted BRCA**. LUAD recall was 27/28; all other class recalls were 1.0.

Other errors: LDA lambda 10 misclassified sample_798 (COAD -> LUAD). LDA lambda 100 also misclassified sample_129 (LUAD -> BRCA). Forest leaf size 3 misclassified sample_507 and sample_129 (both LUAD -> BRCA).

Additional completed course variant: PCA with 20, 50 or 100 components followed by regularized LDA (`lambda=1`) produced 160/161 test accuracy (99.37888%) for each setting; each misclassified sample_798. These are distinct preprocessing variants, not the primary all-gene LDA model.

The majority-class baseline scored 60/161 = 37.26708% test accuracy. No estimator warnings were recorded during the original CV or holdout evaluations.

## Credibility checks already completed

- Saved sample assignments are disjoint; data, labels and split hashes match the holdout manifest.
- All holdout metrics were independently recomputed from saved individual predictions and source labels, including per-class metrics and confusion matrices.
- No exact expression-vector duplicates occur across the train/test split.
- The custom LDA coefficients/intercepts match a dense scikit-learn reference using the exact `S + lambda I` covariance on a synthetic high-dimensional problem.
- An independent scikit-learn PCA-LDA implementation reproduced all 161 saved PCA20-LDA predictions, including the same one error. This reference check is for the PCA variant, not a separate full-covariance fit of the 20,254-feature model.

### Shuffled-label controls

A fixed training-only split used 512 fitting observations and 128 validation observations, generated by `StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=707)` within the original 640 training samples. Five random permutations of the fitting labels were applied, preserving class counts; the validation labels stayed correct. Permutation seeds were 4000 through 4004. Model hyperparameters stayed fixed.

| Fixed model | True-label validation accuracy | Mean shuffled-label accuracy | Shuffled range |
|---|---:|---:|---:|
| `regularized_lda_all_lambda0.1` | 100.00000% | 30.31250% | 24.21875-38.28125% |
| `random_forest_leaf1` | 99.21875% | 35.78125% | 32.81250-38.28125% |

These are negative-control sanity checks, not a formal permutation-test p-value. They support a predictive feature-label relationship. They do not rule out every possible confounder.

### Ten additional training-only validation splits

Fixed models were evaluated on ten 80/20 splits of the original 640 training observations using `StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=20261105)`. Each fit uses 512 observations and validates on 128. These overlapping splits are not ten independent external test cohorts, and no hyperparameters were retuned.

| Fixed model | Mean validation accuracy | Minimum | Maximum |
|---|---:|---:|---:|
| `regularized_lda_all_lambda0.1` | 99.92188% | 99.21875% | 100.00000% |
| `random_forest_leaf1` | 99.60938% | 98.43750% | 100.00000% |

This supports consistently high performance while showing that 100% is not universal across splits.

## Reproduction, saved artifacts and environment

No fitted model binaries were saved. Source code, exact split IDs, parameters, input hashes, predictions and metrics were saved; the fitted estimators can be reconstructed by refitting the fixed pipelines.

| File | Purpose |
|---|---|
| `analysis/pilot.py` | `RidgeLDA`, fixed `build_candidates()` roster and original training-CV driver |
| `analysis/split.json` | Exact 640 training / 161 test sample IDs and their order |
| `analysis/pilot_results.json` | Original five-fold training-only CV results |
| `analysis/evaluate_holdout.py` | Fits the fixed roster on training data and scores the saved test set |
| `analysis/holdout/manifest.json` | Fixed configurations, pre-test choices, input hashes |
| `analysis/holdout/results.json` | Every test prediction, confusion matrix, per-class score and mistake |
| `analysis/holdout/report.md` | Readable complete 17-configuration holdout comparison |
| `analysis/verify_holdout.py` | Original-roster and independent prediction-metric verification |
| `analysis/audit_robustness.py` | Data checks, shuffled-label controls, repeated validations and reference LDA checks |
| `analysis/robustness/controls.json` | Raw saved control and resampling results |
| `analysis/robustness/data_audit.json` | Data/split audit evidence |
| `analysis/robustness/report.md` | Readable credibility audit |
| `analysis/research.md` | Earlier research, lecture map, source links and runner portability note |

Commands from the project root to verify existing evidence without training new models:

```bash
python3 analysis/verify_holdout.py roster
python3 analysis/verify_holdout.py metrics
python3 analysis/audit_robustness.py verify-controls
```

Expected success markers: `HOLDOUT_ROSTER_VERIFIED`, `HOLDOUT_METRICS_VERIFIED`, and `ROBUSTNESS_CONTROLS_VERIFIED`.

To reconstruct the fixed primary models, import `RidgeLDA` from `analysis.pilot`, create the pipelines above, load the two CSVs with `index_col=0`, and fit on rows selected by `split['train_ids']`. Predict rows selected by `split['test_ids']`; compare with labels aligned to those IDs. Keep that order. The original evaluation script has a guard against overwriting existing holdout results. Do not casually rerun the original pilot, which writes historical pilot artifacts.

Environment for completed holdout: Python 3.12.12, scikit-learn 1.7.2, PyTorch 2.8.0+cu128. Four CPU threads were used. The user has a CUDA GPU, but it was inaccessible to this session: `nvidia-smi` failed to communicate with the driver, PyTorch reported CUDA unavailable and CuPy reported no CUDA device. CPU computation completed successfully; no driver or package changes were made.

## Interpretation and remaining work

Safe claim: **Regularized LDA achieved 100% accuracy on this particular 161-sample holdout, supported by very high but occasionally imperfect training-validation results.** Random forest achieved 99.38% on the same holdout.

Do not claim perfect accuracy on future cohorts, clinical cancer detection, causal biomarkers, or a universally best model. The five labels represent tumor types; the data do not include a healthy-control class. Patient/donor/hospital/batch metadata are unavailable, so grouped validation and possible technical confounding cannot be fully audited. Model selection was exploratory, with no nested CV and no external cohort.

Current project direction: use the completed nine-family course comparison, explain preprocessing and model assumptions, and present CV/test metrics, per-class errors, runtime and limitations. All requested course comparisons are complete; remaining writing or presentation work should use the saved results rather than retuning on the exposed test set.
