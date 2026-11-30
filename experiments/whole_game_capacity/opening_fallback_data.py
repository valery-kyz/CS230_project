"""Use the midseason historical fallback in development and prior-season profiles in each opening."""

import argparse

from .midseason_fallback_data import DATA
from .opening_fold_data import FOLDS, ROOT as STRICT_ROOT, prepare_fold


ROOT = STRICT_ROOT.with_name("opening_folds_fallback")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", choices=FOLDS)
    args = parser.parse_args()
    for season in (args.season,) if args.season else FOLDS:
        prepare_fold(season, output_root=ROOT, fallback_data=DATA)
