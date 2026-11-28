# Gates: RNA-seq project presentation

OWNS: presentation/**, output/pdf/rna_seq_presentation.pdf, output/rna_seq_presentation_latex.zip

Scope: Deliver an editable LaTeX deck and a projection-ready PDF with 30 content slides, a cover and closing slide, and a 25-minute plan for five presenters.

- [x] G1: The compiled widescreen PDF has 30 content slides, a cover and a closing slide, with five timed sections and speaker guidance.
  CHECK: python3 presentation/verify.py structure
  EXPECT: PRESENTATION_STRUCTURE_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=ea2f229a50dbfbeecc6b6cf0efebe1211ff4660e820c4d77d6e98610cee10efd; exit=0; EXPECT=matched; output-sha256=ddbc4a620838e440ba9cbf73890523fb14347e0cae20c30b569fe0f9e0758f9f; output-bytes=64; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=0b4b2f01719a/42 entries

- [x] G2: Dataset totals, all nine model rows, baseline, and validation results agree with the archived project evidence.
  CHECK: python3 presentation/verify.py evidence
  EXPECT: PRESENTATION_EVIDENCE_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=bbc26accb20953b641c2e24b88e959bf1b9f50add50c27d5ddf10b4f168349ae; exit=0; EXPECT=matched; output-sha256=15e6874a9766c2a316bada1bb33e9581d6d7c531ff5d67c84170f4e4b1631232; output-bytes=88; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=0b4b2f01719a/42 entries

- [x] G3: The editable ZIP includes its TeX sources, editable charts, figure assets, and speaker notes, and compiles from a clean extraction.
  CHECK: python3 presentation/verify.py package
  EXPECT: PRESENTATION_PACKAGE_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=26648ca7f6cb81f5ae3c21cb649581941845bb311e6e0b5df2a6a03fc77b55ae; exit=0; EXPECT=matched; output-sha256=2a2103a79e39305ede4775c62694881eb36a03d68d5d833cc3339f8081f944cb; output-bytes=72; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=0b4b2f01719a/42 entries

- [x] G4: All rendered slides are legible, visually consistent, and free of clipped or overlapping content.
  EVIDENCE: Reviewed all 32 slide renders in order. Re-rendered the revised PCA slide and confusion matrix and inspected at 1210 x 681. No remaining text collisions, clipped graphics, or illegible study results. PDF SHA-256 01e1fa9fd41aec3ff83daddcab686ae27be529fc2423244e45f5cac3e0c80707.

- [x] G5: The supplied team names appear on the cover and the correct speaker is assigned to each section.
  EVIDENCE: Compared the five names against the user roster and final correction. All appear on the cover and in the correct six-slide footer range and guide, including Mohammad Ali Momtaz.
