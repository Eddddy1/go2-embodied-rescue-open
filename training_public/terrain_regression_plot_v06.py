# SPDX-License-Identifier: Apache-2.0
"""Plot exact v0.5 regression replays; render from v0.6 native diagnostic trace."""
import argparse,csv,gzip
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmark.fetch_assets import ROOT

def run(out):
    with gzip.open(ROOT/"evidence/terrain_regression_v06_traces.csv.gz","rt") as f:
        rows=list(csv.DictReader(f))
    cases=(("yaw",5603,"Fixed | residual 5603","residual"),
           ("guide",5365,"Fixed | guidance 5365","decoupled"),
           ("yaw",5616,"Perturbed | residual 5616","residual"))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    fig,axes=plt.subplots(3,3,figsize=(12,8.5),layout="constrained",facecolor="#f6f8fb")
    for col,(study,seed,label,cand) in enumerate(cases):
        for arm,color in (("reference","#4579a9"),(cand,"#cd7041")):
            tr=[r for r in rows if r["study"]==study and int(r["seed"])==seed and r["branch"]=="original" and r["arm"]==arm]
            x=np.array([float(r["x_m"]) for r in tr]);y=np.array([float(r["y_m"]) for r in tr])
            up=np.array([float(r["upright"]) for r in tr]);load=np.array([float(r["terrain_nonfoot_force_n"]) for r in tr])
            axes[0,col].plot(x,y,color=color,label=arm,lw=1.5)
            axes[0,col].scatter(x[-1],y[-1],color=color,s=22,zorder=3)
            axes[1,col].plot(x,up,color=color,lw=1.4)
            axes[2,col].plot(x,load,color=color,alpha=.75,lw=.8)
        axes[0,col].set_title(label,fontweight="bold",loc="left");axes[0,col].axhline(.8,ls=":",color="#777");axes[0,col].axhline(-.8,ls=":",color="#777")
        axes[0,col].set_ylim(-.95,.95);axes[0,col].legend(loc="upper left",frameon=False)
        axes[1,col].axhline(.55,ls=":",color="#777");axes[1,col].set_ylim(.4,1.05)
        axes[2,col].set_yscale("symlog",linthresh=5);axes[2,col].set_xlabel("Course x (m)")
        for ax in axes[:,col]:ax.set_xlim(0,3.4);ax.grid(alpha=.12)
    axes[0,0].set_ylabel("Lateral position (m)")
    axes[1,0].set_ylabel("Base upright cosine")
    axes[2,0].set_ylabel("Non-foot strip load (N)")
    fig.suptitle("Go2 | v0.5 regression replays\nMeasured MuJoCo state, original known seeds; descriptive not causal",color="#152539",fontweight="bold",fontsize=14)
    fig.savefig(out,bbox_inches="tight",metadata={"Date":None})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    run(p.parse_args().output)
