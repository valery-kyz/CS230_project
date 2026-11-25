# Soft labels above 20 seconds

Compare our earlier fixed `sigmoid((H-A)/sqrt(1+H+A+t))` target with observed outcome credit (loss 0, tie .5, win 1), using **t in minutes** and stints **strictly longer than 20 seconds**. The three-season cohort and original whole-game splits are retained. All 120 previous-season player columns are predeclared; scaling is refitted on retained TRAIN profiles.

Train three model families (linear additive, nonlinear additive and matchup MLP), two labels, three seeds and five linear ridge values: 84 fits. Batch size 1024 and neural L2 .001 remain fixed. Points and time affect labels only. Both variants use identical initial weights and shuffle seeds, and select checkpoints/L2/family using common DEV outcome BCE. Freeze every candidate before TEST scoring. Report common outcome BCE, decisive and all-stint accuracy, formula BCE, duration buckets and paired chronological game intervals.

```sh
.venv/bin/python -m experiments.stints_soft_gt20.prepare
.venv/bin/python -m unittest experiments.stints_soft_gt20.test_targets
.venv/bin/python -m experiments.stints_soft_gt20.run
.venv/bin/python -m experiments.stints_soft_gt20.report
```

The runner builds/verifies target archives automatically. Preparation refuses to overwrite data; `prepare --verify` rechecks it. The runner resumes completed identical fits, refuses changed sources and preserves incomplete fits. A soft score is an experimental advantage label, not a calibrated outright-win probability.

[Results](outputs/comparison/RESULTS.md) · [Data verification](data/verification.json) · [Target verification](data/label_verification.json)
