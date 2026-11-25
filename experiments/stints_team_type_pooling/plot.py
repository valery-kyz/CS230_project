"""Plot saved train/dev BCE histories without fitting or test inference."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR","/tmp/stints_team_type_pooling_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from experiments.stints_unfiltered_bce.train import read_json


ROOT = Path(__file__).resolve().parent/"outputs/team_type_composition"
LABELS = dict(mean="Equal weights",composition="Lineup composition",team_composition="Team + lineup composition")
COLORS = dict(train="#2563eb",dev="#d97706")


def load_histories(root):
    matrix = read_json(root/"matrix.json")
    records = {}
    for mode in matrix["modes"]:
        for seed in matrix["seeds"]:
            directory = root/mode/f"seed_{seed}"
            history = pd.read_csv(directory/"history.csv")
            best = read_json(directory/"metrics.json")["best_epoch"]
            if (not np.array_equal(history.epoch.to_numpy(),np.arange(len(history)))
                    or not np.isfinite(history[["train_bce","dev_bce"]].to_numpy()).all()
                    or not isinstance(best,int) or best not in history.epoch.to_list()
                    or best!=int(history.loc[history.dev_bce.idxmin(),"epoch"])):
                raise ValueError("History and selected dev checkpoint differ")
            records[(mode,seed)] = (history,best)
    return matrix,records


def draw(root,matrix,records,modes,filename):
    seeds = matrix["seeds"]
    figure,axes = plt.subplots(len(modes),len(seeds),figsize=(15.8,4.5*len(modes)+1.1),
                              sharex=True,sharey=True,squeeze=False)
    ymin = min(history[["train_bce","dev_bce"]].to_numpy().min() for history,_ in records.values())
    ymax = max(history[["train_bce","dev_bce"]].to_numpy().max() for history,_ in records.values())
    padding = max((ymax-ymin)*.08, .0001)
    for row,mode in enumerate(modes):
        for column,seed in enumerate(seeds):
            axis = axes[row,column]
            history,best = records[(mode,seed)]
            for partition in ("train","dev"):
                axis.plot(history.epoch,history[f"{partition}_bce"],color=COLORS[partition],
                          linewidth=2,marker="o",markersize=3.5)
            selected = history.loc[history.epoch.eq(best),"dev_bce"].iloc[0]
            axis.scatter([best],[selected],marker="*",s=220,color="#111827",
                         edgecolors="white",linewidths=.7,zorder=5)
            axis.axhline(history.dev_bce.iloc[0],color=COLORS["dev"],alpha=.2,linestyle=":",linewidth=1)
            axis.set_title(f"Seed {seed} · selected epoch {best}",fontsize=12,pad=10)
            axis.set_ylim(ymin-padding,ymax+padding)
            axis.set_xlim(-.45,float(history.epoch.max())+.45)
            axis.set_xticks(np.arange(0,int(history.epoch.max())+1,2))
            axis.ticklabel_format(axis="y",style="plain",useOffset=False)
            axis.grid(alpha=.16)
            axis.spines[["top","right"]].set_visible(False)
            if column==0:
                axis.set_ylabel((LABELS[mode]+"\n") if len(modes)>1 else "BCE",fontsize=11,labelpad=12)
            if row==len(modes)-1:
                axis.set_xlabel("Fine-tuning epoch",fontsize=11)
    title = "Stint loss: team-specific, lineup-conditioned pooling" if len(modes)==1 else "Stint loss: pooling comparison"
    figure.suptitle(title,fontsize=19,weight="bold",y=.985)
    legend = [Line2D([0],[0],color=COLORS["train"],lw=2,label="Train BCE"),
              Line2D([0],[0],color=COLORS["dev"],lw=2,label="Dev BCE"),
              Line2D([0],[0],marker="*",color="none",markerfacecolor="#111827",markersize=13,
                     label="Selected checkpoint")]
    figure.legend(handles=legend,loc="upper center",bbox_to_anchor=(.5,.93 if len(modes)==1 else .96),
                  ncol=3,frameon=False,fontsize=11)
    figure.text(.5,.025,"Evaluation BCE excludes L2. Epoch 0 is the warm-started model with equal pooling weights.\n"
                "Player encoder and 32-profile codebook remain frozen. Dotted line: initial dev BCE.",
                ha="center",fontsize=10,color="#4b5563",linespacing=1.5)
    figure.tight_layout(rect=(0,.095 if len(modes)==1 else .055,1,.85 if len(modes)==1 else .92))
    for suffix in ("png","svg"):
        figure.savefig(root/f"{filename}.{suffix}",dpi=180,facecolor="white")
    plt.close(figure)


def run(run_root=ROOT):
    root = Path(run_root).resolve()
    matrix,records = load_histories(root)
    draw(root,matrix,records,["team_composition"],"loss_team_specific")
    draw(root,matrix,records,matrix["modes"],"loss_all_pooling")
    return dict(team_specific=str(root/"loss_team_specific.png"),all_pooling=str(root/"loss_all_pooling.png"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,default=ROOT)
    args = parser.parse_args()
    print(run(args.run_root))
