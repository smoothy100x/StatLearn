# Speaker guide

Use the slide numbers in the lower right. The cover and the closing slide are unnumbered. The time budget includes both and allows five minutes per speaker. Stop at 25:00 and then take questions if the session allows.

| Clock | Speaker | Slides | Topic |
|---|---|---|---|
| 00:00–05:00 | Aayush Jha | Cover, 01–06 | Dataset and prediction task |
| 05:00–10:00 | Sujit Kumar Nayak | 07–12 | Preprocessing and evaluation |
| 10:00–15:00 | Raj Lohar | 13–18 | Discriminant analysis |
| 15:00–20:00 | Priyam Priyadarshi | 19–24 | Neighbors, density and trees |
| 20:00–25:00 | Mohammad Ali Momtaz | 25–30, Closing | Results and interpretation |

## 00:00–05:00 · Aayush Jha

- **Cover (0:25).** “We compared nine methods from our Statistical Learning course on the same tumor classification task. We wanted to see how far these methods could go when every sample had more than twenty thousand measurements.” The artwork is a concept illustration of tissue, RNA and an expression matrix.
- **01 (0:40).** Give the audience three numbers: 801 tumor samples, 20,531 inputs per sample and five labels. In this supervised learning task the training data supply the label. The model assigns one of those same five labels to a new expression profile.
- **02 (0:40).** Read across the example row. The expression file contains the measured values and the labels file supplies PRAD for this sample. The (x) symbols stand for measurements. Gene indices start at zero, so the final index of 20,530 gives 20,531 columns. Explain that the model receives only the gene features.
- **03 (0:45).** Point out BRCA with 300 samples and COAD with 78. The dataset is imbalanced, so we will use both overall accuracy and a metric that gives each tumor type equal weight. Expand one or two label abbreviations aloud and leave the remaining names on screen.
- **04 (0:45).** Point to one column and compare its color down two rows. Each cell is a class average after standardization. The 40 columns were selected for display from the training data, so the heatmap illustrates expression differences among the classes. It cannot establish which individual genes cause the differences.
- **05 (0:45).** Each dot is a training sample. Colors are class labels added after PCA. Some classes are already separated in two dimensions, and some overlap. The first two components capture about 19.4% of training variance, so this projection is a limited view of what the classifier receives.
- **06 (1:00).** Explain why the dimension matters. With 640 training samples, a centered data matrix has rank at most 639. A covariance built from 20,254 retained features therefore cannot be inverted directly. PCA can lower dimension, and regularization can make the covariance invertible. **Handoff:** “Sujit will explain how we fit those transformations and compare the models fairly.”

## 05:00–10:00 · Sujit Kumar Nayak

- **07 (0:45).** The fixed 80/20 split uses seed 42 and preserves class proportions approximately. We kept the 161 test rows outside the final course comparison's training and selection procedure. We had already seen results on those rows during earlier exploration, which limits how independently we can interpret this test.
- **08 (0:55).** Match rows by sample ID, then remove constant columns and fit transformations using only the fitting partition. In the full training split, 277 genes were constant and 20,254 remained. Explain that even the mean and scale must come from fitting rows. Trees use the filtered features on their original scales.
- **09 (0:55).** Walk through the first two rows of the diagram. Each time, fit on four folds and predict the fifth. Refit the entire preprocessing pipeline in that round. Five validation scores come from five different held-out partitions of the training data.
- **10 (0:40).** We tested 82 configurations including the baseline. For each family, choose highest mean cross-validation macro-F1, followed by mean accuracy and fixed candidate order. Refit the chosen settings on all 640 training samples before calculating the test scores.
- **11 (0:45).** Accuracy counts correct predictions. Macro-F1 averages the five class F1 scores, so a rare class weighs as much as BRCA. Always predicting BRCA gets exactly 60 of the 161 test rows right because 60 test rows are BRCA. That gives 37.27% accuracy even though the classifier never identifies the other four classes.
- **12 (1:00).** Explain that PCA makes new coordinates, each a weighted combination of genes. Read the 10- and 20-component points, about 47.0% and 54.3% cumulative variance. Variance explained describes the representation. We chose the component count by prediction performance in cross-validation. **Handoff:** “Raj will show how the discriminant models use these representations.”

## 10:00–15:00 · Raj Lohar

- **13 (0:45).** Read the decision rule in words. Estimate the probability of each cancer class before observing the expression profile, then multiply by the estimated density of the profile under that class. Predict whichever product is highest. Here the likelihood model is Gaussian and the priors are class proportions in the fitting data.
- **14 (0:55).** Point to the contour shapes. LDA assigns the same covariance to both classes, so the quadratic terms cancel in the comparison. QDA estimates different shapes and orientations, so its boundary can curve. These contours demonstrate the equations in two dimensions, with an illustrative pair of classes.
- **15 (0:45).** Ordinary LDA uses 20 PCA scores in the selected configuration. Each tumor class gets its own mean and prior, while the covariance pools information across classes. This gives a linear decision rule in the reduced space.
- **16 (1:00).** Point to the diagonal shift. Adding (0.1I) raises every covariance eigenvalue by 0.1 and stabilizes the solve. This model uses the 20,254 retained scaled gene features. The implementation uses an equivalent sample-space solve whose matrix size depends on the number of fitting rows, while preserving the estimator.
- **17 (0:50).** With fewer rows per class, separate covariance estimates are harder to fit in the original space. We give both QDA versions 10 PCA scores. Ordinary QDA uses the class covariance as estimated. The regularized version adds 0.1 to each diagonal entry of each class covariance.
- **18 (0:45).** Compare across rows by input, covariance structure and diagonal shift. The two LDA versions differ in representation as well as regularization. The two QDA rows share the input representation, which isolates the difference in covariance treatment. **Handoff:** “Priyam will cover the five classifiers that use distances, density or trees.”

## 15:00–20:00 · Priyam Priyadarshi

- **19 (0:45).** The star is the query. The nearest three points get equal votes, and two blue points make it class A in the diagram. The actual distance calculation uses all retained scaled genes, and validation selected (k=3).
- **20 (0:50).** Explain the sum as one smooth bump per training sample, averaged within the class. In the selected model, each bump is Gaussian and the bandwidth of 10 controls its width in 20-dimensional PCA space. Multiply each density by its class prior and predict the greatest score.
- **21 (0:50).** A tree asks a sequence of threshold questions about individual genes. The selected split at each node reduces class impurity. At a terminal leaf it predicts the most common class. Validation selected the tree with minimum leaf size one and zero cost-complexity pruning.
- **22 (0:55).** Both ensembles train trees on bootstrap samples and predict by class votes. With bagging, all retained genes can compete at each split. The random forest considers a random subset at each split, which can diversify the trees. Our selected settings use 100 and 300 trees, respectively.
- **23 (0:50).** Read the first point, then the plateau. We evaluated prefixes of the fitted 300-tree forests on five training validation folds. The mean goes from 91.88% at one tree to 99.69% at 50, remaining there at the displayed larger sizes. The final tested forest still has 300 trees.
- **24 (0:50).** In this diagnostic we fixed the chosen settings and trained the three models on increasing subsets within the training folds. Mean validation accuracy was already high at 51 rows and the curves level off. Point out the zoomed y-axis and the modest size of the remaining changes. **Handoff:** “Mohammad will compare the test predictions and explain what the high scores establish.”

## 20:00–25:00 · Mohammad Ali Momtaz

- **25 (0:40).** The model scores are close in five-fold cross-validation. Six models have mean accuracy of 99.84%, with the single tree lower at 97.81%. The plot zooms in to show these differences. The 37.50% CV baseline sits below its visible range.
- **26 (0:50).** Move to the saved test split. Regularized LDA gets every one of the 161 rows right. Five models miss one each. One error here is 0.62 percentage points, so even the difference between 99.38% and 100% is a single prediction. The baseline is 37.27%.
- **27 (0:45).** Identify the ranking and one detail the accuracy chart hides. PCA + LDA and random forest both hit 160/161, but their macro-F1 scores differ because they miss different classes. KDE has the lowest accuracy among the nine at 97.52%, still high on this split. Remind the audience that the test had been seen in earlier work.
- **28 (0:45).** Read the matrix from true label on the left to predicted class on top. The random forest's only off-diagonal count is LUAD to BRCA. PCA + LDA instead predicts LUAD for a COAD sample. Since COAD has fewer test samples, that one error carries a larger cost for that class's recall.
- **29 (0:55).** On the same validation partition, refit with fitting labels shuffled five times while preserving class counts. The stars show the true-label accuracies, and diamonds show means after shuffling. Regularized LDA falls from 100% to 30.31% on average. The forest falls from 99.22% to 35.78%. This checks whether the model relies on the feature–label relationship. Label-correlated collection or processing effects remain possible.
- **30 (0:45).** Within this dataset, several methods worked well. Ten additional resplits of the original training set gave means near 100% for regularized LDA and the forest. These resplits overlap and reuse the same cohort. A new cohort and collection metadata are the next evidence needed. All data here are tumor samples, so the task covers assignment among the five represented types.
- **Closing (0:20).** “Our conclusion is that several classical methods classify the represented tumor types accurately on this dataset. We would need independent data to estimate performance elsewhere. Thank you.” Leave the reference slide visible for questions.

## Short answers for discussion

- **Does 161/161 prove 100% population accuracy?** It is an observed count. An exact 95% binomial interval is approximately 97.73% to 100% under its sampling assumptions. The interval cannot account for earlier test exposure or a change of cohort.
- **Why did label shuffling land around 30%, rather than 20%?** The classes and predictions are unevenly distributed. Twenty percent is the expectation for uniform random guesses among five classes. The result of these shuffles also depends on the classifier's prediction frequencies.
- **Why PCA for some models?** The covariance and kernel density estimates were easier to use in a reduced space. Regularized LDA uses a positive diagonal shift to handle the full retained input instead.
- **What is macro-F1?** For each class, F1 is the harmonic mean of its precision and recall. Macro-F1 averages these five values with equal weight per class.
- **Did every model see the same test rows?** Yes. The test row IDs and labels are shared across the reported comparisons. Feature representations differ by model and are fitted on training rows.
