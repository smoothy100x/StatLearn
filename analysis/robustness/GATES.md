# Gates: credibility and course-only scope

OWNS: analysis/robustness/**, analysis/audit_robustness.py

Scope: Check that the unusually high scores survive a data and implementation audit, use shuffled-label controls and fixed-model training resampling, and give an appropriately limited course-only recommendation.

- [x] G1: Input hashes, disjoint sample assignments, source labels and the existing test metrics reconcile
  CHECK: python3 analysis/audit_robustness.py verify-data
  EXPECT: ROBUSTNESS_DATA_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=62e420f50a04123002043f2c5c770fbd2d25d4ae2bb4cd4c92aefad567919994; exit=0; EXPECT=matched; output-sha256=c39be54674087a319cfb891facd940917d740167574088d286f8ca743f8b86bd; output-bytes=74; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries

- [x] G2: Saved controls and repeated training validations support a measured conclusion about predictive signal
  CHECK: python3 analysis/audit_robustness.py verify-controls
  EXPECT: ROBUSTNESS_CONTROLS_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=39842aee994d2278374195472676f542a022e91913ed138d70aa8e43a78f3d34; exit=0; EXPECT=matched; output-sha256=4835e1c8f1676033d4b8c1fa3f923bca334665ae38329c1b15aa8dc5e3047f25; output-bytes=201; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries

- [x] G3: The recommendation uses taught models and distinguishes a perfect observed split from guaranteed generalization
  EVIDENCE: analysis/robustness/report.md recommends only Week 9 regularized LDA and Week 6 random forest as project classifiers. It preserves the 161-sample holdout results, reports the 10 additional training-only splits (including imperfect results), explains that five shuffled-label runs are controls rather than a formal p-value test, and identifies unavailable donor/batch metadata as an unresolved limitation. The final answer will affirm the course-only scope while avoiding a guarantee of perfect generalization. Independent sklearn reference checks and prediction-based metric reconciliation passed.
