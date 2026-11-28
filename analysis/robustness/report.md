# Credibility checks and course-only recommendation

The original holdout score is reproduced by saved predictions and labels. These checks support strong signal within this dataset, while preserving the distinction between a perfect observed split and guaranteed accuracy.

## Data and implementation audit

- The 640 training IDs and 161 test IDs do not overlap.
- No exact expression-vector duplicates occur across the split.
- Predictors contain gene columns only. Sample IDs and cancer labels are excluded.
- All source hashes and saved test metrics reconcile.
- A dense sklearn LDA reference matches the custom lecture estimator on a high-dimensional synthetic problem.
- The independent sklearn PCA-LDA reference reproduces the original 160/161 predictions exactly.

## Shuffled-label negative controls

A fixed split of the original training data was used: 512 fitting observations and 128 validation observations. Training labels were shuffled five times for each fixed model, preserving class counts. Validation labels stayed unchanged. This is a sanity check, not a formal permutation significance test.

| Model | True-label validation accuracy | Mean shuffled-label accuracy | Shuffled range |
|---|---:|---:|---:|
| linear_svm_all_C0.01 | 99.22% | 22.03% | 12.50-30.47% |
| regularized_lda_all_lambda0.1 | 100.00% | 30.31% | 24.22-38.28% |
| random_forest_leaf1 | 99.22% | 35.78% | 32.81-38.28% |

## Additional course-model validations

Ten further fixed 80/20 splits of the original 640 training observations were used. Settings remained unchanged; none of these controls changes the original test result. Splits overlap and are not ten independent external datasets.

| Model | Mean validation accuracy | Range |
|---|---:|---:|
| regularized_lda_all_lambda0.1 | 99.922% | 99.219-100.000% |
| random_forest_leaf1 | 99.609% | 98.438-100.000% |

## Project scope

Use regularized LDA from notes/W09.pdf page 2 as the main classifier, and random forest from notes/W06.pdf pages 6-7 as the comparison. The existing course-only models already provide very high accuracy. There is no demonstrated requirement to add an outside predictive method for this assignment. Focus the report on preprocessing, covariance singularity and regularization, model assumptions, training-only tuning, held-out performance, per-class results, and limitations.

The correct claim is that regularized LDA achieved 100% on this 161-sample holdout, supported by high but sometimes imperfect validation performance on other splits. Do not promise perfect performance generally.

Unobserved donor, hospital or batch structure cannot be audited because the supplied files lack that metadata. Shuffled-label controls establish dependence on labels but cannot rule out technical confounding. The target is discrimination among five tumor types, and there are no healthy controls.

Method reference: https://scikit-learn.org/stable/auto_examples/model_selection/plot_permutation_tests_for_classification.html
Leakage reference: https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
