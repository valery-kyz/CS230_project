"""Fixed historical soft-label formula, using minutes rather than seconds."""
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.stints_unfiltered_bce import train as base
from . import prepare

FORMULA="sigmoid((H-A)/sqrt(1+H+A+duration_seconds/60)); a=b=c=1"
KINDS=("outcome","soft")


def soft_targets(home,away,seconds):
    home,away,seconds=(np.asarray(value,np.float64) for value in (home,away,seconds))
    if (home.ndim!=1 or not len(home) or home.shape!=away.shape or home.shape!=seconds.shape
        or not all(np.isfinite(value).all() for value in (home,away,seconds))
        or (home<0).any() or (away<0).any() or (seconds<=0).any()
        or (home!=np.floor(home)).any() or (away!=np.floor(away)).any()):
        raise ValueError("Require aligned nonnegative point counts and positive seconds")
    z=(home-away)/np.sqrt(1.+home+away+seconds/60.)
    return np.exp(-np.logaddexp(0.,-z)).astype(np.float32)


def load(directory,split,partition):
    with np.load(Path(directory)/f"{split}_labels.npz",allow_pickle=False) as archive:
        if set(archive.files)!={"row_indices","home_points","away_points","seconds","soft_target","outcome_target"}:
            raise ValueError("Unexpected label archive fields")
        labels={name:archive[name] for name in archive.files}
    np.testing.assert_array_equal(labels["row_indices"],partition["row_indices"])
    np.testing.assert_array_equal(labels["outcome_target"],partition["target"])
    expected=soft_targets(labels["home_points"],labels["away_points"],labels["seconds"])
    np.testing.assert_array_equal(labels["soft_target"],expected)
    expected_outcome=np.where(labels["home_points"]>labels["away_points"],1.,np.where(labels["home_points"]<labels["away_points"],0.,.5)).astype(np.float32)
    np.testing.assert_array_equal(labels["outcome_target"],expected_outcome)
    if not (labels["seconds"]>20.).all():raise ValueError("Strict duration boundary violated")
    return labels


def prepare_labels(data_dir=prepare.DATA):
    root=Path(data_dir).resolve()
    files={}
    summaries={}
    for policy in prepare.POLICIES:
        audit=pd.read_parquet(root/policy/"stints_audit.parquet")
        for seed in prepare.SEEDS:
            directory=root/policy/f"seed_{seed}"
            profiles=np.load(directory/"profiles.npy",mmap_mode="r",allow_pickle=False)
            for split in prepare.SPLITS:
                part=base.load_partition(directory,split,len(profiles))
                rows=audit.iloc[part["row_indices"]]
                home=rows.home_points.to_numpy(np.float64)
                away=rows.away_points.to_numpy(np.float64)
                seconds=rows.duration_seconds.to_numpy(np.float64)
                labels=dict(row_indices=part["row_indices"],home_points=home,away_points=away,seconds=seconds,
                    soft_target=soft_targets(home,away,seconds),outcome_target=part["target"])
                path=directory/f"{split}_labels.npz"
                if path.exists():
                    existing=load(directory,split,part)
                    for key in labels:np.testing.assert_array_equal(existing[key],labels[key])
                else:np.savez_compressed(path,**labels)
                load(directory,split,part)
                files[str(path)]=base.digest(path)
                summaries[f"{policy}/seed_{seed}/{split}"]=dict(examples=len(home),soft_mean=float(labels["soft_target"].mean()),
                    soft_min=float(labels["soft_target"].min()),soft_max=float(labels["soft_target"].max()))
    result=dict(status="passed",formula=FORMULA,duration_units="minutes",files_sha256=files,partitions=summaries)
    base.write_json(root/"label_verification.json",result)
    return result


if __name__=="__main__":
    result=prepare_labels()
    print(dict(status=result["status"],label_archives=len(result["files_sha256"]),formula=FORMULA))
