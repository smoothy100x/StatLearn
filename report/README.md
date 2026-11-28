# RNA-Seq classifier report

This is an IEEE-style, two-column LaTeX research report covering the dataset, nine course classifiers, training-only diagnostics, saved test results, credibility checks, and limitations. Author details are intentionally omitted.

## Build the PDF

From this directory, run:

```bash
python3 build.py
```

Requirements: a working `pdflatex` and `bibtex` installation with the standard LaTeX base, AMS, graphics and hyperref packages. IEEEtran and the required Times/Courier/Helvetica font resources are included locally; the build script sets TeX search/cache directories to the project. No system installation or administrator access is required. On Overleaf, upload the source package and choose `main.tex` with pdfLaTeX; the platform normally already supplies the same fonts.

The editable entry point is `main.tex`. Model explanations, results, and appendices are in `sections/`. Add author details through the currently empty `\author{}` command. References use `references.bib` and IEEE's numbered bibliography style. Figures are embedded from `figures/`; mathematical plots are vector PDFs.

## Evidence and regeneration

- `evidence/facts.json` contains computed dataset summaries and selected model scores.
- `evidence/exploration.npz` contains training-only arrays used in exploration plots.
- `evidence/diagnostics.json` records all new training-size experiments and forest-prefix votes. It contains only original training observations.
- `evidence/figure_data.json` and `figure_manifest.json` trace figures to numeric evidence or label them conceptual/synthetic.
- `artwork_prompt.txt` contains the exact prompt for the custom conceptual illustration, produced using built-in image_gen and saved as `figures/tissue_expression_concept.png`. It is not measured imagery or experimental evidence.
- `analysis_snapshot/` contains original saved split, selected configuration evidence, predictions, controls and the relevant model implementations.

The saved test set was evaluated before this extended model comparison. The paper discloses that chronology. New model settings were selected through training CV; additional report diagnostics neither tune against nor include test observations.

To regenerate the figures after extracting the archive as a folder inside the original project, run `python3 report/make_figures.py` from the project root. To regenerate the new training diagnostics, the original dataset must exist at `TCGA-PANCAN-HiSeq/data.csv` and `labels.csv`; the script refuses to overwrite completed diagnostics. Dataset files are intentionally excluded from this report package. The public source is https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq (CC BY 4.0).

The report can be compiled without rerunning any model. For a standalone archive, `make_figures.py` uses `analysis_snapshot/` when the original project's analysis directory is unavailable.

## Resource provenance

IEEEtran.cls and IEEEtran.bst were downloaded from CTAN's IEEEtran distribution. Their original copyright/license headers are retained. Local font resources come from TeX Live's `times`, `courier` and `helvetic` packages; upstream package metadata/license notices are retained in `texmf/`.

The new course-comparison ensembles use literal hard majority voting. The auxiliary historical random-forest controls use scikit-learn probability averaging and are identified in the text and figure labels. No claims about clinical deployment, prospective diagnosis or external-cohort validation are made.
