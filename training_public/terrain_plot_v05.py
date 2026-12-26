# SPDX-License-Identifier: Apache-2.0
"""Plot measured v0.5 experiment receipts, with no training/evaluation rerun."""
import argparse,gzip,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmark.fetch_assets import ROOT

def run(out):
    ev=ROOT/"evidence"
    yaw=json.loads((ev/"terrain_yaw_v05.json").read_text())
    guide=json.loads((ev/"terrain_guidance_v05.json").read_text())
    with gzip.open(ev/"terrain_getup_ppo_v05_training.json.gz","rt") as f:rec=json.load(f)
    recoveries=[(json.loads((ev/(stem+".json")).read_text()),arm) for stem,arm in
                (("terrain_getup_v05","cem"),("terrain_getup_dynamic_v05","cem_dynamic"),("terrain_getup_ppo_v05","ppo"))]
    labels=("SUCCESS","FALL","OUT_OF_CORRIDOR","STALL")
    def counts(rows):
        return [sum(r["status"]==k for r in rows) for k in labels]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    fig,axs=plt.subplots(2,2,figsize=(11,7.2),layout="constrained",facecolor="#f6f8fb")
    colors=["#7292bd","#f0a34d","#3eaa87","#9ca8b5"]
    names=["Success","Fall","Exit","Stall"]
    def stacked(ax,series,title):
        vals=np.array(series);x=np.arange(3);base=np.zeros(3)
        for i in range(4):
            ax.bar(x,vals[:,i],bottom=base,color=colors[i],width=.6,label=names[i])
            for j,v in enumerate(vals[:,i]):
                if v:ax.text(j,base[j]+v/2,str(v),ha="center",va="center",fontweight="bold",color="#152539")
            base+=vals[:,i]
        ax.set_xticks(x,["Frozen","Reference","v0.5"]);ax.set_ylim(0,19)
        ax.set_ylabel("Episodes (18 per arm)");ax.set_title(title,loc="left",fontweight="bold");ax.grid(axis="y",alpha=.15)
    stacked(axs[0,0],[counts(yaw["test"][k]) for k in ("frozen","reference","residual")],"A | Learned 12-joint residual")
    stacked(axs[0,1],[counts(guide["test"][k]["trials"]) for k in ("frozen","reference","decoupled")],"B | Decoupled course guidance")
    axs[0,1].legend(loc="upper left",bbox_to_anchor=(1,1),frameon=False)
    ax=axs[1,0];x=np.arange(3)
    results=[]
    for d,arm in recoveries:
        ss=d["test"][arm]["summary"];c=ss["crouched"];s1=ss["side_left"];s2=ss["side_right"]
        results.append((c["success"],c["n"],s1["success"]+s2["success"],s1["n"]+s2["n"]))
    ax.bar(x-.17,[a/b for a,b,c,d in results],width=.34,color=colors[0],label="Crouched")
    ax.bar(x+.17,[c/d for a,b,c,d in results],width=.34,color=colors[1],label="Full side")
    for i,(a,b,c,d) in enumerate(results):
        ax.text(i-.17,a/b+.03,f"{a}/{b}",ha="center");ax.text(i+.17,c/d+.03,f"{c}/{d}",ha="center")
    ax.set_xticks(x,["2-keyframe CEM","3-keyframe CEM","PPO"]);ax.set_ylim(0,1.12);ax.set_ylabel("Stable stance fraction")
    ax.set_title("C | Pose recovery (candidate only)",loc="left",fontweight="bold");ax.legend(frameon=False,loc="upper right")
    ax=axs[1,1]
    ax.plot([r["steps"] for r in yaw["curve"]],[r["successes"] for r in yaw["curve"]],label="Terrain residual",color=colors[2],lw=2)
    ax.plot([r["step"] for r in rec["rollouts"]],[r["successes"] for r in rec["rollouts"]],label="Recovery PPO",color=colors[1],lw=2)
    ax.set_title("D | Actual cumulative train successes",loc="left",fontweight="bold");ax.set_xlabel("Native PPO transitions")
    ax.set_ylabel("Completed successful episodes");ax.legend(frameon=False);ax.grid(alpha=.2)
    fig.suptitle("Go2 v0.5 | Simulation results and learning evidence\nIndependent protocols; all candidates experimental, default unchanged",fontsize=15,fontweight="bold",color="#182433")
    fig.savefig(out,bbox_inches="tight",metadata={"Date":None})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    run(p.parse_args().output)
