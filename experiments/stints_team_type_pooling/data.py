"""Attach train-only franchise identities to the frozen stint input arrays."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_unfiltered_bce import train as base


IDENTITY_COLUMNS = ["row_index","home_team_id","away_team_id"]


def identity_projection(path,expected_count=None):
    """Read only source-row and NBA-team identities, never scores or labels."""
    frame = pd.read_parquet(path,columns=IDENTITY_COLUMNS)
    if list(frame.columns) != IDENTITY_COLUMNS or not len(frame):
        raise ValueError("Require the source-row and home/away team identity projection")
    for column in IDENTITY_COLUMNS:
        values = frame[column]
        if (not np.issubdtype(values.dtype,np.number) or np.issubdtype(values.dtype,np.bool_)
                or values.isna().any()):
            raise ValueError("Team/source identities must be numeric integers")
    values = frame.to_numpy(np.float64)
    if (not np.isfinite(values).all() or np.any(values != np.floor(values))
            or np.any(np.abs(values)>=2**53)):
        raise ValueError("Require finite exact integer team/source identities")
    values = values.astype(np.int64)
    values = values[np.argsort(values[:,0],kind="stable")]
    if (not np.array_equal(values[:,0],np.arange(len(values)))
            or (expected_count is not None and len(values) != expected_count)):
        raise ValueError("Source-row identities must be complete, unique and contiguous from zero")
    if np.any(values[:,1:]<=0) or np.any(values[:,1]==values[:,2]):
        raise ValueError("Require distinct positive home and away NBA team IDs")
    digest = hashlib.sha256()
    digest.update(b"stint-team-identity-v1:row_index,home_team_id,away_team_id\0")
    digest.update(np.asarray(values,dtype="<i8").tobytes())
    return values,digest.hexdigest()


def _train_rows(directory):
    """Recover training membership for the vocabulary without reading targets."""
    with np.load(directory/"train.npz",allow_pickle=False) as archive:
        if set(archive.files) != {"home_indices","away_indices","target","row_indices"}:
            raise ValueError("Unexpected training archive fields")
        rows = archive["row_indices"]
    if (rows.ndim!=1 or rows.dtype!=np.int64 or not len(rows) or np.any(rows<0)
            or len(np.unique(rows))!=len(rows)):
        raise ValueError("Invalid training source-row identities")
    return rows


def validate_team_vocabulary(vocabulary):
    if not isinstance(vocabulary,dict) or not vocabulary:
        raise ValueError("Require a nonempty team vocabulary")
    for team,index in vocabulary.items():
        if (not isinstance(team,str) or not team.isascii() or not team.isdigit()
                or str(int(team))!=team or not 0<int(team)<2**53
                or isinstance(index,bool) or not isinstance(index,int) or index<1):
            raise ValueError("Require canonical NBA team IDs and positive vocabulary indices")
    if sorted(vocabulary.values()) != list(range(1,len(vocabulary)+1)):
        raise ValueError("Team vocabulary indices must be contiguous and unique")
    return dict(vocabulary)


def load_cache(directory,*,training=True):
    if not isinstance(training,bool):
        raise ValueError("training must be boolean")
    directory = Path(directory).resolve()
    profiles,manifest,preprocessing = base.load_profiles(directory)
    names = ("train","dev") if training else ("test",)
    partitions = {name:base.load_partition(directory,name,len(profiles)) for name in names}
    if training:
        base.ensure_disjoint(*partitions.values())
        training_rows = partitions["train"]["row_indices"]
    else:
        training_rows = _train_rows(directory)
        if np.intersect1d(training_rows,partitions["test"]["row_indices"]).size:
            raise ValueError("Training and test source-row identities overlap")
    count = None
    summary_path = directory/"summary.json"
    if summary_path.exists():
        count = base.read_json(summary_path).get("source_stints")
        if count is not None and (isinstance(count,bool) or not isinstance(count,int) or count<1):
            raise ValueError("Invalid declared source-stint count")
    identity_path = directory.parent/"stints_audit.parquet"
    identities,identity_hash = identity_projection(identity_path,count)
    if np.any(training_rows>=len(identities)):
        raise ValueError("Training membership is absent from the source identity audit")
    training_ids = np.unique(identities[training_rows,1:])
    vocabulary = {str(int(team)):index for index,team in enumerate(training_ids,start=1)}
    validate_team_vocabulary(vocabulary)
    attached = {}
    for name,partition in partitions.items():
        rows = partition["row_indices"]
        if np.any(rows>=len(identities)):
            raise ValueError("Stint membership is absent from the source identity audit")
        encoded = np.array([[vocabulary.get(str(int(team)),0) for team in row]
                            for row in identities[rows,1:]],np.int64)
        attached[name] = partition | dict(home_team_ids=encoded[:,0],away_team_ids=encoded[:,1],
                                         team_oov=np.any(encoded==0,axis=1))
    return dict(directory=directory,profiles=profiles,manifest=manifest,preprocessing=preprocessing,
        partitions=attached,team_vocabulary=vocabulary,num_teams=len(vocabulary)+1,
        hashes=base.provenance(directory),team_identity_sha256=identity_hash,
        team_identity_path=str(identity_path),team_identity_columns=list(IDENTITY_COLUMNS))
