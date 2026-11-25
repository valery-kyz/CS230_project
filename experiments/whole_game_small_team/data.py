"""Add train-only global or season-specific team identities to whole-game data."""
from dataclasses import replace
from pathlib import Path
import re

import numpy as np
import pandas as pd

from experiments.whole_game_player_vectors import data as source


DEFAULT_DATA = source.DEFAULT_DATA
TEAM_COLUMNS = ["home_team_id", "away_team_id"]


def team_ids(frame):
    values = frame[TEAM_COLUMNS].to_numpy(np.float64)
    source.require(np.isfinite(values).all() and np.all(values > 0)
        and np.all(values < 2**53) and np.all(values == np.floor(values))
        and np.all(values[:, 0] != values[:, 1]), "Require distinct positive integer home/away NBA team IDs")
    return values.astype(np.int64)


def seasons(frame):
    source.require("season" in frame and frame.season.notna().all(), "Require canonical NBA season labels")
    values = frame.season.to_numpy()
    source.require(all(isinstance(s,str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}",s)
        and int(s[-2:]) == (int(s[:4])+1)%100 for s in values), "Require canonical NBA season labels")
    return values


def team_keys(frame,team_scope):
    ids = team_ids(frame)
    if team_scope == "global":
        return np.array([[str(int(team)) for team in row] for row in ids])
    labels = seasons(frame)
    return np.array([[f"{season}|{int(team)}" for team in row] for season,row in zip(labels,ids)])


def validate_team_vocabulary(mapping,team_scope):
    source.require(team_scope in {"global","season"}, "Unknown team identity scope")
    if team_scope == "global":
        source.validate_vocabulary(mapping)
        return
    source.require(isinstance(mapping,dict) and len(mapping)>0, "Invalid team-season vocabulary")
    for key in mapping:
        source.require(isinstance(key,str) and key.count("|") == 1, "Invalid team-season vocabulary")
        season,team = key.split("|")
        seasons(pd.DataFrame(dict(season=[season])))
        source.require(team.isascii() and team.isdigit() and str(int(team)) == team and 0 < int(team) < 2**53,
                       "Invalid team-season vocabulary")
    source.require(all(isinstance(value,int) and not isinstance(value,bool) for value in mapping.values())
        and sorted(mapping.values()) == list(range(1,len(mapping)+1)), "Invalid team-season vocabulary indices")


def load_cache(directory=DEFAULT_DATA, *, training=True, team_scope="global"):
    source.require(team_scope in {"global","season"}, "Unknown team identity scope")
    directory = Path(directory).resolve()
    cache = source.load_cache(directory, training=training)
    columns = TEAM_COLUMNS + (["season"] if team_scope == "season" else [])
    training_teams = pd.read_parquet(directory/"train_audit.parquet", columns=columns)
    keys = team_keys(training_teams,team_scope)
    ordered = sorted(set(keys.flat),key=(lambda key:int(key)) if team_scope == "global"
                     else lambda key:(key.split("|")[0],int(key.split("|")[1])))
    mapping = {key:index for index,key in enumerate(ordered,start=1)}
    validate_team_vocabulary(mapping,team_scope)
    splits = {}
    for name,split in cache["splits"].items():
        audit = pd.read_parquet(directory/f"{name}_audit.parquet", columns=["game_id", "array_index", "split", *columns])
        source.require(np.array_equal(audit.game_id.astype(str), split.game_ids)
            and np.array_equal(audit.array_index, np.arange(len(split)))
            and audit["split"].eq(name).all(), "Team IDs must follow the saved game order")
        keys = team_keys(audit,team_scope)
        encoded = np.array([[mapping.get(key,0) for key in row] for row in keys], np.int32)
        features = split.features | {f"{side}_team_id":encoded[:, i:i+1] for i,side in enumerate(("home","away"))}
        splits[name] = replace(split, features=features)
    # Bind the training-derived team vocabulary to its source even in inference-only caches.
    return cache | dict(splits=splits,team_vocabulary=mapping,team_scope=team_scope,
                        team_training_audit_sha256=source.file_hash(directory/"train_audit.parquet"))
