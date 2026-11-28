# Gene Expression Cancer Classification

Python code for comparing statistical learning classifiers on the UCI Gene Expression Cancer RNA-Seq dataset. The final comparison is in `analysis/compare_course_models.py` and uses the `RidgeLDA` implementation in `analysis/pilot.py`.

## Setup

Download and extract the [UCI dataset](https://archive.ics.uci.edu/static/public/401/gene+expression+cancer+rna+seq.zip) so `TCGA-PANCAN-HiSeq/data.csv` and `TCGA-PANCAN-HiSeq/labels.csv` exist at the repository root. Install Python dependencies with:

```bash
python3 -m pip install numpy pandas scipy scikit-learn threadpoolctl
```

Create the original stratified split and run the comparison from the repository root:

```bash
python3 - <<'PY'
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv('TCGA-PANCAN-HiSeq/data.csv', index_col=0)
labels = pd.read_csv('TCGA-PANCAN-HiSeq/labels.csv', index_col=0)
y = labels.loc[data.index, 'Class'].to_numpy()
train, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
with open('analysis/split.json', 'w') as f:
    json.dump({'seed': 42, 'train_ids': data.index[train].tolist(),
               'test_ids': data.index[test].tolist()}, f, indent=2)
PY
python3 analysis/compare_course_models.py
```

The comparison writes its results under `analysis/course_comparison/`. Some supplementary scripts use artifacts produced by earlier experiment stages. The saved test split was examined during earlier experiments and is not independent external validation.
