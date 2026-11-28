# Gates: complete course classifier comparison

OWNS: analysis/course_comparison/**, analysis/compare_course_models.py, analysis/finish_course_export.py, analysis/verify_course_comparison.py, PROJECT_HANDOFF.md

Scope: compare the nine agreed course classifiers and a majority baseline using the saved split, training-only selection, saved predictions, and independently verified metrics.

- [x] G1: the experiment records all nine course families, disjoint saved assignments, training-fold preprocessing, fixed search grids and selection before scoring test observations
  CHECK: python3 analysis/verify_course_comparison.py design
  EXPECT: COURSE_DESIGN_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=7ba8ca180b1f7c3666fe2468ba1cec6439dd5b417dfe5cd3fd5545306b53fac9; exit=0; EXPECT=matched; output-sha256=fa08dc9cbfdb189ba50c212630353682e56ff56fd4e6e343304b793b78c6d410; output-bytes=23; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries

- [x] G2: every selected classifier has complete five-fold validation predictions and 161 test predictions whose accuracy, macro-F1, per-class scores and confusion matrices agree with source labels
  CHECK: python3 analysis/verify_course_comparison.py metrics
  EXPECT: COURSE_METRICS_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=2157b0fe07bf3d8c1445ad73f46cb1d92ed42c06f32dccb0d1f1cfdabab6ca97; exit=0; EXPECT=matched; output-sha256=bd6f3f0e3171c30b3cf32da4e646d53de7fa6d921543b08476963f9061fa1b90; output-bytes=24; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries

- [x] G3: the Gaussian implementations match independent dense references, and the completed report and handoff contain the measured comparisons and exposed-test limitation
  CHECK: python3 analysis/verify_course_comparison.py report
  EXPECT: COURSE_REPORT_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=9dd4ee09176baf1b5ee43bdb09365e6a120df11f496406b9e481a2031e8379a5; exit=0; EXPECT=matched; output-sha256=afebf7f0caf5368b0e91054a8b3524412b98ba7494e7b593ce32a0934c9327fd; output-bytes=139; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries
