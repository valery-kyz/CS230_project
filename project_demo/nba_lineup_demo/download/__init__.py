"""Acquire resumable raw NBA snapshots by stage."""

import logging
from pathlib import Path


LOG = logging.getLogger(__name__)
STATS_REQUEST_HEADERS = {"x-nba-stats-origin": "stats", "x-nba-stats-token": "true"}


def acquire(raw_dir: Path, stage: str = "all") -> int:
    """Run the requested stages and return 1 if any acquisition remains unresolved."""
    from . import boxscores, profiles, stints

    collectors = {
        "profiles": profiles.collect,
        "stints": stints.collect,
        "boxscores": boxscores.collect,
    }
    if stage != "all" and stage not in collectors:
        raise ValueError(f"Unknown acquisition stage: {stage}")

    # Run each selected stage even if a previous stage failed.
    selected = collectors if stage == "all" else (stage,)
    incomplete = False
    for name in selected:
        LOG.info("Acquiring %s", name)
        try:
            failures = collectors[name](Path(raw_dir))
        except Exception as error:
            LOG.error("%s acquisition failed: %s", name, error)
            incomplete = True
            continue

        if failures:
            LOG.error("%s acquisition has %d unresolved inputs. Retry stage %s.", name, failures, name)
            incomplete = True

    return int(incomplete)
