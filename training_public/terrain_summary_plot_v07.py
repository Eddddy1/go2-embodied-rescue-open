# SPDX-License-Identifier: Apache-2.0
"""Plot v0.7 measured receipts; distinct cohorts remain visibly separate."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmark.fetch_assets import ROOT
def run(out):
    ev=ROOT/"evidence"
    def get(n):return json.loads((ev/(n+".json")).read_text())
    route=get("terrain_route_recovery_v07");route2=get("terrain_route_compare_v07")
    fall=get("terrain_dynamic_recovery_v07");gen=get("terrain_generalization_v07");nav=get("nav_terrain_adapter_v07")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    fig,axs=plt.subplots(2,2,figsize=(13,7.5),layout="constrained",facecolor="#f6f8fb")
    ax=axs[0,0];x=np.arange(2)
    baseline=[route["arms"]["no_recovery"]["summary"]["success"],route2["arms"]["no_recovery"]["summary"]["success"]]
    rec=[route["arms"]["recovery"]["summary"]["success"],route2["arms"]["v06_student"]["summary"]["success"]]
    ax.bar(x-.17,baseline,width=.34,color="#91a3b8",label="No recovery");ax.bar(x+.17,rec,width=.34,color="#3c9e82",label="Student recovery")
    for i,(a,b) in enumerate(zip(baseline,rec)):ax.text(i-.17,a+.2,f"{a}/12",ha="center");ax.text(i+.17,b+.2,f"{b}/12",ha="center")
    ax.set_xticks(x,["First cohort","Second cohort"]);ax.set_ylim(0,12.7);ax.set_title("A | Continuous four-waypoint routes",loc="left",fontweight="bold");ax.legend(frameon=False)
    ax=axs[0,1];arms=["direct","teacher","v06_BC","v07_BC_cont","v07_DAgger_cont"];x=np.arange(len(arms))
    left=[fall["test"][k]["summary"]["left"]["success"] for k in arms];right=[fall["test"][k]["summary"]["right"]["success"] for k in arms]
    ax.bar(x-.17,left,width=.34,color="#d86b52",label="−Y force (20)");ax.bar(x+.17,right,width=.34,color="#3c9e82",label="+Y force (19)")
    for i,(a,b) in enumerate(zip(left,right)):ax.text(i-.17,a+.2,f"{a}/20",ha="center",fontsize=8);ax.text(i+.17,b+.2,f"{b}/19",ha="center",fontsize=8)
    ax.set_xticks(x,["Direct","Teacher","v0.6 BC","v0.7 BC","v0.7 DAgger"],rotation=15,ha="right");ax.set_ylim(0,22);ax.set_title("B | Strict bounded dynamic-fall recovery",loc="left",fontweight="bold");ax.legend(frameon=False)
    ax=axs[1,0];arms=["frozen","reference","decoupled","combined_v05","contact_risk_v06"];x=np.arange(len(arms));base=np.zeros(len(arms))
    for k,c,l in zip(("SUCCESS","FALL","OUT_OF_CORRIDOR","STALL","TIMEOUT"),("#3c9e82","#d86b52","#e4a544","#91a3b8","#c6cdd5"),("Success","Fall","Exit","Stall","Timeout")):
        v=np.array([gen["arms"][a]["metrics"]["all"][k] for a in arms])
        ax.bar(x,v,bottom=base,color=c,width=.7,label=l)
        for i,n in enumerate(v):
            if n:ax.text(i,base[i]+n/2,str(n),ha="center",va="center",fontsize=8)
        base+=v
    ax.set_xticks(x,["Frozen","235D ref","Decoupled","v0.5 combo","v0.6 risk"],rotation=15,ha="right");ax.set_ylim(0,44);ax.set_title("C | Broad terrain locked test (40 per arm)",loc="left",fontweight="bold");ax.legend(frameon=False,ncol=5,fontsize=8,loc="upper center")
    ax=axs[1,1];arms=["frozen","terrain","adapter"];x=np.arange(3);base=np.zeros(3)
    for k,c,l in zip(("REACHED","FALL","OBSTACLE_CONTACT","OUT_OF_BOUNDS","TIMEOUT"),("#3c9e82","#d86b52","#e4a544","#8795b7","#c6cdd5"),("Reached","Fall","Contact","Exit","Timeout")):
        v=np.array([nav["test"][a]["metrics"]["all"][k] for a in arms])
        ax.bar(x,v,bottom=base,color=c,width=.65,label=l)
        for i,n in enumerate(v):
            if n:ax.text(i,base[i]+n/2,str(n),ha="center",va="center",fontsize=9)
        base+=v
    ax.set_xticks(x,["GRU + frozen","GRU + 235D","GRU + 235D + feedback"]);ax.set_ylim(0,14);ax.set_title("D | New feedback test (12 per arm)",loc="left",fontweight="bold");ax.legend(frameon=False,ncol=5,fontsize=8,loc="upper center")
    fig.suptitle("Go2 v0.7 | Dynamic-fall recovery and terrain/navigation evidence\nSeparate held-out simulated cohorts, no hardware or safety certification",fontsize=15,fontweight="bold",color="#182433")
    fig.savefig(out,bbox_inches="tight",metadata={"Date":None})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);run(p.parse_args().output)
