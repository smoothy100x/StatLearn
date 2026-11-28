1. **Research-informed:** Start with a standardized **linear SVM**, comparing **elastic-net multinomial logistic regression** for an interpretable gene panel. Regularization controls overfitting when genes vastly outnumber samples. Select through training cross-validation; no algorithm is universally best. [SVM guidance](https://scikit-learn.org/stable/modules/svm.html), [elastic-net paper](https://www.jstatsoft.org/article/view/v033i01).

2. **Notes only:** Use **regularized LDA**, estimating covariance as Σ̂ + λI. Week 9 explicitly addresses your many-genes/few-samples problem. Compare Week 6’s **random forest**. :codex-file-citation{path="/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn/notes/W09.pdf" purpose="source"} :codex-file-citation{path="/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn/notes/W06.pdf" purpose="source"}

For either route, match files by sample ID, exclude IDs from predictors, then reserve a **stratified 20% test set**. Fit constant-gene filtering, scaling and any gene selection inside training folds; tune with repeated stratified five-fold cross-validation. Evaluate the locked test set once. [Leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

My preliminary five-fold CV on 640 training samples achieved **100% SVM accuracy** and **99.84% regularized-LDA accuracy**; all **161 test samples remain untouched**. [Pilot evidence](</home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn/analysis/pilot_results.json>).

**I recommend the notes-only route for your coursework:** strong preliminary performance with a direct theoretical justification. Report class balance, preprocessing, assumptions, tuning, majority baseline, test accuracy, macro-F1, per-class recall, confusion matrix, uncertainty and limitations. External validation remains necessary. These samples support [tumor-type classification](https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq); they cannot establish cancer detection in healthy people.

CUDA is unavailable in this session; CPU computation completed successfully.

Unlazy: 5 gates met; 0 unmet or abandoned.
