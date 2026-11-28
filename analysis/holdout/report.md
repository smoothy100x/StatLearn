# Final holdout comparison

All original configurations were fitted on 640 training samples and evaluated on the same 161 reserved samples. No settings were changed based on test scores.

These samples have now been used for evaluation; further tuning should not treat this split as an unseen test set.

| Configuration | Chosen by prior CV | Correct | Test accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| linear_svm_all_C0.01 | yes | 161/161 | 100.00% | 1.0000 |
| linear_svm_all_C0.1 |  | 161/161 | 100.00% | 1.0000 |
| linear_svm_all_C1 |  | 161/161 | 100.00% | 1.0000 |
| linear_svm_ANOVA500_C0.01 | yes | 161/161 | 100.00% | 1.0000 |
| linear_svm_ANOVA500_C0.1 |  | 161/161 | 100.00% | 1.0000 |
| linear_svm_ANOVA500_C1 |  | 161/161 | 100.00% | 1.0000 |
| regularized_lda_all_lambda0.1 | yes | 161/161 | 100.00% | 1.0000 |
| regularized_lda_all_lambda1 |  | 161/161 | 100.00% | 1.0000 |
| regularized_lda_all_lambda10 |  | 160/161 | 99.38% | 0.9900 |
| regularized_lda_all_lambda100 |  | 159/161 | 98.76% | 0.9848 |
| PCA20_regularized_lda_lambda1 | yes | 160/161 | 99.38% | 0.9900 |
| PCA50_regularized_lda_lambda1 |  | 160/161 | 99.38% | 0.9900 |
| PCA100_regularized_lda_lambda1 |  | 160/161 | 99.38% | 0.9900 |
| random_forest_leaf1 | yes | 160/161 | 99.38% | 0.9947 |
| random_forest_leaf3 |  | 159/161 | 98.76% | 0.9893 |
| elastic_net_logistic_ANOVA500_C0.1 |  | 159/161 | 98.76% | 0.9893 |
| elastic_net_logistic_ANOVA500_C1 | yes | 161/161 | 100.00% | 1.0000 |
| majority_baseline |  | 60/161 | 37.27% | 0.1086 |

## Test class counts

BRCA: 60, COAD: 16, KIRC: 30, LUAD: 28, PRAD: 27

## Errors by configuration

- linear_svm_all_C0.01: None
- linear_svm_all_C0.1: None
- linear_svm_all_C1: None
- linear_svm_ANOVA500_C0.01: None
- linear_svm_ANOVA500_C0.1: None
- linear_svm_ANOVA500_C1: None
- regularized_lda_all_lambda0.1: None
- regularized_lda_all_lambda1: None
- regularized_lda_all_lambda10: sample_798: COAD -> LUAD
- regularized_lda_all_lambda100: sample_798: COAD -> LUAD; sample_129: LUAD -> BRCA
- PCA20_regularized_lda_lambda1: sample_798: COAD -> LUAD
- PCA50_regularized_lda_lambda1: sample_798: COAD -> LUAD
- PCA100_regularized_lda_lambda1: sample_798: COAD -> LUAD
- random_forest_leaf1: sample_129: LUAD -> BRCA
- random_forest_leaf3: sample_507: LUAD -> BRCA; sample_129: LUAD -> BRCA
- elastic_net_logistic_ANOVA500_C0.1: sample_507: LUAD -> BRCA; sample_129: LUAD -> BRCA
- elastic_net_logistic_ANOVA500_C1: None

## Interpretation

Report the prior CV choices as the primary models. The complete fixed roster is included because the user requested every configuration; do not retune or choose a new configuration by this table.
One test sample changes accuracy by about 0.62 percentage points. Perfect accuracy on this finite split does not imply perfect performance on future cohorts.
Raw predictions, per-class precision/recall/F1, confusion matrices and warnings are stored in results.json. Configurations and input hashes were recorded before scoring in manifest.json.
CUDA is unavailable in this environment; these estimators were evaluated on CPU.
