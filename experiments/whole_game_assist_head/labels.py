"""Extract directed assists from cached plays and align them to the game-model slots."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


OUTPUT = Path(__file__).resolve().parent / "outputs"
TARGETS = OUTPUT / "labels"
ASSIST = re.compile(r"\(([^()]+?)\s+\d+\s+AST\)", re.I)


@lru_cache(maxsize=30000)
def name_key(name):
    return "".join(ch for ch in unicodedata.normalize("NFKD", str(name)).lower() if ch.isalnum())


def extract_game(game_id, box, pbp):
    columns = ["teamId", "personId", "firstName", "familyName", "nameI", "assists"]
    players = pq.ParquetFile(box).read(columns=columns, use_threads=False).to_pylist()
    names, teams, official = defaultdict(set), {}, {}
    for player in players:
        pid, tid = player["personId"], player["teamId"]
        if not pid:
            continue
        teams[pid] = tid
        official[pid] = player["assists"] or 0
        for name in (player["familyName"], player["nameI"], f"{player['firstName']} {player['familyName']}"):
            if name:
                names[tid, name_key(name)].add(pid)
    plays = pq.ParquetFile(pbp).read(columns=["shotResult", "description", "teamId", "personId"],
                                     use_threads=False).to_pydict()
    pairs, attributed = Counter(), Counter()
    for shot, text, team, scorer in zip(plays["shotResult"], plays["description"], plays["teamId"], plays["personId"]):
        if str(shot).lower() != "made" or teams.get(scorer) != team:
            continue
        match = ASSIST.search(text or "")
        if match:
            candidates = names[team, name_key(match[1])] - {scorer}
            if len(candidates) == 1:
                passer, = candidates
                pairs[passer, scorer] += 1
                attributed[passer] += 1
    # Use only passer-games whose resolved assist counts match their official box score.
    rows = [(game_id, passer, scorer, count) for (passer, scorer), count in pairs.items()
            if attributed[passer] == official[passer]]
    return rows, (game_id, sum(official.values()), sum(attributed.values()), sum(r[-1] for r in rows))


def prepare():
    from ..whole_game_teammate_pre_norm.replicate import prepare_split
    from ..whole_game_teammate_pre_norm.forward import load_panel

    historical = pd.read_parquet(prepare_split(45) / "games.parquet").game_id.tolist()
    later, _ = load_panel()
    ids = historical + [record["game_id"] for record, *_ in later]
    files = {}
    for kind, suffix, legacy in (("boxscores", "boxscore_traditional", "player_game_stats"), ("stints", "pbp", "stints")):
        roots = [Path("project/data") / raw / kind / "cache" for raw in ("raw_9seasons", "raw_6seasons", "raw_2026_27")]
        roots.append(Path("data_engineering/cache") / legacy)
        files[kind] = {p.name.split("_")[0]: p for root in roots for p in root.glob(f"*/*_{suffix}.parquet")}
    OUTPUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool, TemporaryDirectory(dir=OUTPUT) as tmp:
        work = Path(tmp) / "labels"
        work.mkdir()
        events, audits = [], []
        for rows, audit in pool.map(extract_game, ids, (files["boxscores"][g] for g in ids), (files["stints"][g] for g in ids)):
            events.extend(rows)
            audits.append(audit)
        df = pd.DataFrame(events, columns=["game_id", "passer", "scorer", "count"])
        df.to_parquet(work / "pairs.parquet", index=False)
        audit = pd.DataFrame(audits, columns=["game_id", "official", "mapped", "reconciled"])
        audit.to_parquet(work / "audit.parquet", index=False)
        stats = {name: subset[["official", "mapped", "reconciled"]].sum().to_dict()
                 for name, subset in audit.groupby(np.where(audit.game_id.isin(historical), "historical", "later"))}
        (work / "coverage.json").write_text(json.dumps(stats, indent=2) + "\n")
        work.rename(TARGETS)


def dense_labels(data, roster, pairs):
    """Make [game, home/away, passer, scorer] counts. Exclude invalid rotation pairs."""
    ids = pd.Index(data["game_id"])
    if not ids.is_unique:
        raise ValueError("Duplicate game IDs")
    frame = pairs.loc[pairs.game_id.isin(ids)].copy()
    lookup = roster[["game_id", "player_id", "side", "slot"]]
    for role in ("passer", "scorer"):
        frame = frame.merge(lookup.rename(columns={"player_id": role, "side": f"{role}_side", "slot": f"{role}_slot"}),
                            how="left", on=["game_id", role], validate="many_to_one")
    same = frame.passer_side.eq(frame.scorer_side) & frame.passer.ne(frame.scorer)
    width = data["home_weights"].shape[1]
    counts = np.zeros((len(ids), 2, width, width), dtype=np.float32)
    for side, name in enumerate(("home", "away")):
        rows = frame.loc[same & frame.passer_side.eq(name)]
        g = ids.get_indexer(rows.game_id)
        p, q = (rows[k].to_numpy(dtype=int) for k in ("passer_slot", "scorer_slot"))
        valid = data[f"{name}_coplay"][g, p, q] > 0
        valid &= (data[f"{name}_weights"][g, p] > 0) & (data[f"{name}_weights"][g, q] > 0)
        counts[g[valid], side, p[valid], q[valid]] = rows["count"].to_numpy()[valid]
    return counts


if __name__ == "__main__":
    if not TARGETS.exists():
        prepare()
