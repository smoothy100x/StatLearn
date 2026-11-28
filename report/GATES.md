# Gates: IEEE-style research report

OWNS: report/**, output/pdf/statistical_learning_report.pdf, output/statistical_learning_latex.zip, PROJECT_HANDOFF.md

Scope: produce a researched, two-column LaTeX report of 10-15 main pages plus optional appendices, explaining the dataset, all nine course classifiers, real training diagnostics, verified results, limitations, and illustrated graphics; include PDF and complete editable sources.

- [x] G1: all numerical tables and reported model results agree with the saved predictions, source data and experiment manifests
  CHECK: python3 report/verify_report.py facts
  EXPECT: PAPER_FACTS_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=26e0c646bb6338809020a377c6910f66dc0ab413d83f898dcc520487652e0d97; exit=0; EXPECT=matched; output-sha256=7d9a83dd0f86e3e463555350ab9bee16752ec5275a935518d7d61782b279645d; output-bytes=21; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries

- [x] G2: data figures have traceable numerical inputs, new training diagnostics exclude test observations, and generated conceptual artwork has a saved prompt and explicit illustrative caption
  CHECK: python3 report/verify_report.py figures
  EXPECT: PAPER_FIGURES_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=c3b5078bc76738f77a1e2dcba87c432aa49c6cb3549dd232b73a008016c9dea4; exit=0; EXPECT=matched; output-sha256=457fc2f8411d1f9d302e7e7729fa4b556bce514946d211c69bbc39ac3c2351ce; output-bytes=23; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries

- [x] G3: the compiled IEEE-style PDF has 10-15 main pages, a separate appendix, two text columns, resolved references, and no overflowing boxes
  CHECK: python3 report/verify_report.py pdf
  EXPECT: PAPER_PDF_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=d36d9bcd79a3ec289ac87ddc7690a9ba59edca76b92e632ec881574e56363aa8; exit=0; EXPECT=matched; output-sha256=9aeb227d5bf5c8d673ed1fab38a379e234c29f8e6b69257e9a0cf5024f960fee; output-bytes=51; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries

- [x] G4: the delivered source archive includes the LaTeX, bibliography, figures, analysis scripts, numerical evidence and reproducible build instructions
  CHECK: python3 report/verify_report.py package
  EXPECT: PAPER_PACKAGE_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=901886be5ec8c2efb14c8c9e2e577f8d0ae33181396e37b8e7acfd5e26671a77; exit=0; EXPECT=matched; output-sha256=54bbad9d9f9f1f5d202c9a6150d667a680b5efcb404476fe1d84dad3c64e5d8e; output-bytes=23; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries

- [x] G5: every rendered page has been visually reviewed for readable figures, balanced columns, intact equations and captions, and absence of clipped or overlapping content
  EVIDENCE: Reviewed all 15 rendered pages in report/qa/complete-sheet-1.png and complete-sheet-2.png, plus the final revised appendix at report/qa/last-page-final.png. Figures, equations, captions and columns are intact; no clipping or overlaps observed. PDF SHA-256 40d8ddb13668ea084a4b8199a44faa86df3cf6c9ba3aeb833d962e714626d636.
