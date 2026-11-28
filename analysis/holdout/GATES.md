# Gates: final holdout comparison

OWNS: analysis/holdout/**, analysis/evaluate_holdout.py, analysis/verify_holdout.py, analysis/pilot.py

Scope: Refit all previously evaluated configurations on the saved training split, measure performance on the saved test split, and report every result without test-based retuning.

- [x] G1: The evaluated roster and saved sample assignments match the original pilot
  CHECK: python3 analysis/verify_holdout.py roster
  EXPECT: HOLDOUT_ROSTER_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=6f0632f2e5b483507c8afc10d620d7c9219d37dcac0c3561c02885d2242762fe; exit=0; EXPECT=matched; output-sha256=0a064daa31b909035b49b2d227b94c31462a904ef8ffe22ea2758ed0213506ed; output-bytes=24; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries

- [x] G2: Every model's reported metrics and mistakes agree with its saved predictions and source labels
  CHECK: python3 analysis/verify_holdout.py metrics
  EXPECT: HOLDOUT_METRICS_VERIFIED
  EVIDENCE: automatic-evidence=v1; definition-sha256=bbaa0b2ab9276f9cd03511e28984c23b23d742bf14619ca888caf7ace8a6b17a; exit=0; EXPECT=matched; output-sha256=a73fd70afa468d5ea2a81009ffbfcafcc8bee0476e78a739c8d7ebc69ec448d6; output-bytes=25; shell=/bin/sh; cwd=/home/benfox/Desktop/Desktop/Code Studio/Project/Stat Learn; path=3d73631c73e5/40 entries

- [x] G3: All results are reported with test counts and without selecting settings using test scores
  EVIDENCE: report.md lists all original 17 configurations plus a majority baseline, correct counts, test accuracy, macro-F1 and error IDs. results.json contains all 161 labeled predictions per configuration and class confusion matrices. manifest.json freezes the roster and one training-CV choice per family before test predictions; no model or parameter was added after viewing scores. The prior CV choices for SVM, regularized LDA and elastic net each score 161/161; random forest leaf1 scores 160/161. Report states the test set is now exposed and cannot be reused for further tuning. GPU recheck failed; CPU run completed without estimator warnings. The temporary supervisor-free runner adaptation already documented in analysis/research.md is used for executable evidence.
