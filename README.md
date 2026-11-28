# Gene Expression Cancer Classification

Python code, dataset and saved results for a statistical learning course project comparing classifiers on the UCI Gene Expression Cancer RNA-Seq dataset.

- `analysis/compare_course_models.py` implements the course-model comparison, using `RidgeLDA` from `analysis/pilot.py`.
- `analysis/course_comparison/summary.csv` and `report.md` summarize cross-validation and test results. The JSON files contain the saved configurations and detailed results.
- `analysis/robustness/` and `analysis/holdout/` contain earlier diagnostic and holdout results.
- `analysis/split.json` records the train and test sample IDs.

The saved test split was examined during earlier experiments. The results do not constitute independent external validation.

## Dataset and setup

The dataset comes from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq). Unpack the expression matrix after cloning:

```bash
gzip -dk TCGA-PANCAN-HiSeq/data.csv.gz
python3 -m pip install numpy pandas scipy scikit-learn threadpoolctl
```

The comparison script writes to `analysis/course_comparison/` and refuses to overwrite the saved plan and results. To rerun it, first move that directory elsewhere, then run `python3 analysis/compare_course_models.py` from the repository root. Some supplementary scripts require artifacts from earlier experiment stages.
