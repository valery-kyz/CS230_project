# Data preparation

[`prepare.py`](prepare.py) reads the raw snapshot, checks season and phase
coverage, and builds one eligible game cohort. The main comparison shuffles
whole games from the latest three seasons. Earlier seasons are training only.

[`overlap.py`](overlap.py) turns lineup intervals into home teammate, away
teammate, and opponent overlap matrices in seconds. The matrices follow the
same roster order as the model inputs.

[`profiles.py`](profiles.py) cleans the 507 features defined in
[`feature_plan.json`](feature_plan.json). The main comparison takes the prior
regular-season profile first and uses the final same-season, same-phase profile
when the opening profile is missing. Supplemental snapshots come from the
`--profile-dir` inputs. A player without a profile keeps their slot and minutes.

Fit the preprocessor on distinct profile keys matched to the shared recent
training games. All models reuse it for validation, test, and raw inference.

Preparation writes one `.npz` file per split, Parquet indexes for inspection,
`preprocessing.json`, and `manifest.json`. The manifest records split counts,
coverage, exclusions, and unresolved acquisition gaps.
