"""Read and validate the frozen feature-selection contract for this experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_FEATURE_SET = EXPERIMENT / "feature_set.json"


def feature_set_id(spec):
    content = {key: value for key, value in spec.items() if key != "feature_set_id"}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_feature_set(path=DEFAULT_FEATURE_SET):
    spec = json.loads(Path(path).read_text())
    original, selected, excluded = [spec[key] for key in
                                    ("original_feature_names", "feature_names", "excluded_feature_names")]
    for values in (original, selected, excluded):
        if (not isinstance(values, list) or not values or any(not isinstance(value, str) or not value for value in values)
                or len(values) != len(set(values))):
            raise ValueError("Feature lists must contain distinct, nonempty names")
    if (not set(excluded) <= set(original) or set(selected) & set(excluded)
            or selected != [name for name in original if name not in set(excluded)]):
        raise ValueError("Selected features must preserve original order after the frozen exclusions")
    if (spec["original_feature_count"] != len(original) or spec["feature_count"] != len(selected)
            or spec["excluded_feature_count"] != len(excluded)):
        raise ValueError("Feature counts disagree with their lists")
    if (spec.get("profile_source_policy") != "regular_season_only"
            or spec.get("missing_profile_policy") != "training_imputation_with_presence_flag"
            or "has_season_profile" not in selected):
        raise ValueError("Require regular-season profiles and the explicit missing-profile flag")
    if spec.get("feature_set_id") != feature_set_id(spec):
        raise ValueError("Frozen feature_set_id does not match its contents")
    return spec
