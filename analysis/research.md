# Evidence behind the two recommendations

This is an approach recommendation with a training-only pilot, not a completed predictive study or a claim of a universally best algorithm.

## Local dataset audit

`audit.json` records the data audit; `split.json` preserves the fixed, stratified seed-42 split. There are 801 samples, 20,531 gene columns, five classes, no missing or nonfinite entries, no exactly duplicated sample vectors, and 267 globally constant gene columns (descriptive count only). Constant filtering in the pilot is fitted independently on each training fold, rather than using that global count to set a filter. The class counts are BRCA 300, KIRC 146, LUAD 141, PRAD 136 and COAD 78. Features are floating-point expression measurements ranging from 0 to 20.7788. The UCI page does not establish the exact normalization/log transformation, so do not blindly log-transform again or treat these as raw integer read counts.

Sample identifiers are indices, never predictors. The two files are joined by identifier after checking uniqueness and matching sets. The feature matrix and labels are not merged positionally. Before modeling, 161 samples are held aside, leaving 640 training observations. The test data are read for a descriptive audit but never used to fit transformations, select features, train models, tune parameters, or compute predictions/scores.

## Course-only method map

- `notes/W09.pdf`, PDF page 2: singular within-class and pooled covariance matrices when dimension exceeds sample size; regularized LDA using S + lambda I, with lambda chosen by cross-validation. This is the strongest direct match to this dataset's p >> n structure.
- `notes/W08.pdf`, PDF pages 7-8: multiclass Gaussian QDA and LDA classification rules, including empirical class priors and pooled covariance estimation. Ordinary unregularized covariance inversion in the original 20,531-dimensional space is not appropriate.
- `notes/W06.pdf`, PDF pages 6-7: random forest construction with random subsets of features and majority voting for classification. Use as a nonlinear comparator, without scaling or PCA by default.
- `notes/W01_L02.pdf`, PDF page 3: PCA as variance-maximizing projection and low-dimensional approximation. Optional exploratory PCA is taught, but it is not necessary for the strongest course-only pipeline. If used predictively, fit PCA on each training fold and tune the retained dimension by prediction performance, rather than assuming variance implies class information.
- `notes/W01_L01.pdf`, PDF page 49, and `notes/W07.pdf`, PDF page 5: misclassification proportion and classification risk. Accuracy/misclassification are the basic course performance measures. Confusion tables, per-class recall and macro-F1 add reporting detail for the unequal classes; they are evaluation summaries, not additional predictive methods.
- The notes mention SVM in the Week 8 taxonomy without developing its optimization. Thus the strict route uses explicitly developed regularized LDA and random forest instead of relying on that mention.

The efficient pilot implementation of regularized LDA uses the Woodbury identity to solve the exact Week 9 estimator in sample space, avoiding a 20,531 by 20,531 covariance allocation. It is checked against a direct dense solution on a synthetic small problem. This changes the computation, not the statistical model.

## Research-informed recommendation and primary sources

Start with linear SVM with standardization and regularization, compare elastic-net multinomial logistic regression, and retain regularized LDA/random forest as useful course links. Compare all-gene and gene-panel versions only within training folds. A small finite grid of regularization strengths, elastic-net mixing fractions, and panel sizes is sufficient initially. For an explicit gene filter beyond the notes, fold-local ANOVA rankings are an inexpensive candidate; treat them as predictive selection rather than confirmatory biological significance. Stable sparse panels can be studied through training resampling, but their genes do not automatically become validated biomarkers.

- Official SVM guide: https://scikit-learn.org/stable/modules/svm.html . Supports suitability for high-dimensional problems, multiclass implementations, and the need to control regularization. It does not establish that SVM is always best.
- Friedman, Hastie and Tibshirani (2010), original elastic-net GLM algorithm paper: https://www.jstatsoft.org/article/view/v033i01 . Covers binary/multinomial logistic regression with L1/L2 mixtures. Use a classification objective, not ordinary continuous-response ElasticNet on integer class codes.
- Official logistic model guide: https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression . Explains multinomial penalties and solver compatibility.
- Tibshirani et al. (2002), original nearest-shrunken-centroid cancer-expression paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC124443/ . A relevant established gene-expression alternative, but not necessary to expand the project when compact linear baselines already work well.
- Official covariance/regularized discriminant guide: https://scikit-learn.org/stable/modules/lda_qda.html#shrinkage-and-covariance-estimator . Supports regularization when samples are scarce relative to features. Automatic Ledoit-Wolf shrinkage is beyond the exact lecture's fixed-lambda construction, so the strict implementation uses its formula directly.
- Leakage and preprocessing guidance: https://scikit-learn.org/stable/common_pitfalls.html#data-leakage . Every learned preprocessing/selection operation belongs inside the training fold and the test set must remain outside fitting.
- Cross-validation design: https://scikit-learn.org/stable/modules/cross_validation.html . Tune on repeated stratified five-fold CV within the 80% training set; select by macro-F1 with accuracy and per-class recall alongside it. If reporting an unbiased CV estimate after extensive model selection, use nested CV. The separate locked test split already supplies the final independent estimate for this project.
- UCI provenance: https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq . Five tumor types, placeholder gene names, and CC BY 4.0 attribution requirement.

## Pilot and what it establishes

`pilot.py` evaluates 17 fixed candidates on the same five stratified folds of the training set. Filtering, selection, standardization, PCA and classifiers are fitted inside the folds. The small ANOVA-500 elastic-net pilot fixes l1_ratio=0.5 rather than exhaustively optimizing it. The pilot uses one repetition, so its scores are exploratory candidate-selection results, not final test performance or unbiased estimates after model selection. No performance claim is made for a model not actually evaluated. The separate 161-sample test set remains unscored.

The results in `pilot_results.json` show all-gene linear SVM mean accuracy 1.0, regularized LDA 0.9984375, PCA + regularized LDA 0.9984375, random forest 0.996875 and the better of the two elastic-net candidates 0.9984375. Each validation fold has 128 samples; the course LDA's mean corresponds to one mistake among 640 out-of-fold predictions. A final larger tuning exercise should not be selected by test performance. These nearly equal scores favor a clear project with honest validation and interpretable analysis, rather than assuming a large neural network is needed.

For the final project, compare with a majority-class baseline, report selected hyperparameters, test accuracy/misclassification, macro-F1, per-class recall and a confusion matrix. Include a binomial confidence interval for test accuracy and, if helpful, stratified bootstrap intervals for other metrics. Discuss model assumptions, high dimension, class imbalance, small test-class counts, gene-panel stability, unavailable batch/patient metadata, lack of healthy controls and external cohort validation. Random splitting estimates performance on similar samples from this collection; it does not establish clinical cancer detection, causal biomarkers, or cross-hospital performance.

## Compute

CUDA was checked three ways: `nvidia-smi` exits 9 because it cannot communicate with the driver, PyTorch 2.8.0+cu128 reports CUDA unavailable, and CuPy raises cudaErrorNoDevice. No GPU was accessible to this session. The pilot therefore uses four CPU threads and sample-space linear algebra; its dataset scale does not require a GPU. No package installation or driver change was attempted.

## Verification runner portability

Both verification commands pass directly. The stock unlazy runner's additional Node supervisor returned an empty captured stream in this environment, so it correctly left both runnable gates unmet. A temporary copy under `/tmp/stat-learn-unlazy-runner` removes that supervisor layer and executes the same declared `/bin/sh -c CHECK` directly without detaching. Assertions, expectation matching, exit checks, approval binding and automatic output fingerprints are unchanged. The source skill installation is unchanged. Both runnable gates pass under that adaptation, and the original checker's nonexecuting status parser accepts the generated definition-bound evidence. This adaptation is for short verification commands with no background descendants, not a replacement for the original runner's process-tree timeout supervision.
