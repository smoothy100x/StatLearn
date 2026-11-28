# Gene Expression Cancer Classification

A statistical learning course project comparing nine classification methods on the UCI Gene Expression Cancer RNA-Seq dataset.

- `output/pdf/` contains the report and presentation.
- `output/` contains the editable LaTeX packages.
- `analysis/` contains model scripts, splits, and saved results.
- `report/` and `presentation/` contain the LaTeX sources, figures, and build instructions.
- `notes/` contains the course notes used to select models.
- `PROJECT_HANDOFF.md` describes the experiments and their limitations.

## Dataset setup

The expression matrix is stored compressed to fit GitHub's file-size limit. After cloning, run:

```bash
gzip -dk TCGA-PANCAN-HiSeq/data.csv.gz
```

This creates `TCGA-PANCAN-HiSeq/data.csv` alongside `labels.csv`, as expected by the analysis scripts. The dataset is from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq) and is distributed under CC BY 4.0.

The reported test set was examined during earlier experiments. The scores describe this dataset and split, and should not be treated as independent external validation.
