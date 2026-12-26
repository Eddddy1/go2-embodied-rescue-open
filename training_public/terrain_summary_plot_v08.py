# SPDX-License-Identifier: Apache-2.0
"""Plot measured v0.8 outcomes; independent cohorts remain distinct."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmark.fetch_assets import ROOT
def run(out):
    def get(s):return json.loads((ROOT/"evidence"/(s+".json")).read_text())
    residual=get("terrain_dynamic_residual_v08");finish=get("terrain_dynamic_recenter_stand_v08")
    route=get("terrain_route_replan_v08");nav=get("nav_terrain_train_v08")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    fig,axs=plt.subplots(2,2,figsize=(13,7.5),layout="constrained",facecolor="#f6f8fb")
    ax=axs[0,0];x=np.arange(4)
    keys=("direct","v06","v07_BC","candidate")
    bars=[residual["test"][k]["summary"]["all"]["success"] for k in keys]
    ax.bar(x,bars,color=["#91a3b8","#416e9b","#e4a544","#3c9e82"],width=.65)
    for i,n in enumerate(bars):ax.text(i,n+.5,f"{n}/38",ha="center")
    ax.set_xticks(x,["Direct","v06","v07 BC","v08 PPO"]);ax.set_ylim(0,40);ax.set_title("A | Residual PPO diagnostic test",loc="left",fontweight="bold")
    ax=axs[0,1];x=np.arange(2);a=[finish[k]["base"]["summary"]["all"]["success"] for k in ("validate","test")];b=[finish[k]["candidate"]["summary"]["all"]["success"] for k in ("validate","test")]
    totals=[finish[k]["base"]["summary"]["all"]["eligible"] for k in ("validate","test")]
    ax.bar(x-.18,a,width=.36,color="#91a3b8",label="Original");ax.bar(x+.18,b,width=.36,color="#3c9e82",label="Refined recenter")
    for i,(aa,bb,n) in enumerate(zip(a,b,totals)):ax.text(i-.18,aa+.5,f"{aa}/{n}",ha="center");ax.text(i+.18,bb+.5,f"{bb}/{n}",ha="center")
    ax.set_xticks(x,["Validation","Fresh test"]);ax.set_ylim(0,41);ax.set_title("B | Final bounded stable stance",loc="left",fontweight="bold");ax.legend(frameon=False)
    ax=axs[1,0];x=np.arange(2);a=[route[k]["v07"]["summary"]["success"] for k in ("validation","test")];b=[route[k]["v08"]["summary"]["success"] for k in ("validation","test")]
    ax.bar(x-.18,a,width=.36,color="#91a3b8",label="v0.7 unchanged");ax.bar(x+.18,b,width=.36,color="#3c9e82",label="v0.8 replan")
    for i,(aa,bb,n) in enumerate(zip(a,b,(8,12))):ax.text(i-.18,aa+.15,f"{aa}/{n}",ha="center");ax.text(i+.18,bb+.15,f"{bb}/{n}",ha="center")
    ax.set_xticks(x,["Validation","Fresh test"]);ax.set_ylim(0,13);ax.set_title("C | Paired continuous route completion",loc="left",fontweight="bold");ax.legend(frameon=False)
    ax=axs[1,1];x=np.arange(4);base=np.zeros(4);arms=("old","bc","dagger","teacher")
    for status,color,label in zip(("REACHED","FALL","OBSTACLE_CONTACT","OUT_OF_BOUNDS","TIMEOUT"),("#3c9e82","#d86b52","#e4a544","#91a3b8","#c6cdd5"),("Reached","Fall","Contact","Bounds","Timeout")):
        v=np.array([nav["test"][a]["metrics"]["all"][status] for a in arms]);ax.bar(x,v,bottom=base,width=.65,color=color,label=label)
        for j,n in enumerate(v):
            if n:ax.text(j,base[j]+n/2,str(n),ha="center",va="center",fontsize=8)
        base+=v
    ax.set_xticks(x,["Old GRU","Native BC","Native DAgger","Teacher"]);ax.set_ylim(0,28);ax.set_title("D | Same-gait navigation test",loc="left",fontweight="bold");ax.legend(frameon=False,ncol=5,fontsize=8,loc="upper center")
    fig.suptitle("Go2 v0.8 | Actual simulated bounded-recovery and navigation outcomes\nSeparate locked cohorts; terminal stance does not certify peak displacement safety",fontweight='bold',fontsize=15,color="#182433")
    fig.savefig(out,bbox_inches="tight",metadata={"Date":None})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);run(p.parse_args().output)
