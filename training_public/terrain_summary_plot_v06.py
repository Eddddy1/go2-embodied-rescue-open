# SPDX-License-Identifier: Apache-2.0
"""Plot v0.6 matched simulation outcomes and actual student training loss."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from benchmark.fetch_assets import ROOT
def run(out):
    ev=ROOT/"evidence"
    ab=json.loads((ev/"terrain_combined_v06.json").read_text())
    stu=json.loads((ev/"terrain_getup_student_v06.json").read_text())
    hand=json.loads((ev/"terrain_recovery_handoff_scan_v06.json").read_text())
    colors=["#3c9e82","#d86b52","#e4a544","#91a3b8"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    fig,axs=plt.subplots(2,2,figsize=(12.5,7.5),layout="constrained",facecolor="#f6f8fb")
    arms=("frozen","reference","decoupled","v05_residual","combined_v05","contact_risk_v06")
    keys=("SUCCESS","FALL","OUT_OF_CORRIDOR","STALL")
    x=np.arange(6);base=np.zeros(6);ax=axs[0,0]
    for k,c,l in zip(keys,colors,("Success","Fall","Exit","Stall")):
        v=np.array([sum(r["status"]==k for r in ab["test"][a]) for a in arms])
        ax.bar(x,v,bottom=base,color=c,width=.7,label=l)
        for i,n in enumerate(v):
            if n:ax.text(i,base[i]+n/2,str(n),ha="center",va="center",color="#183044",fontweight="bold")
        base+=v
    ax.set_xticks(x,["Frozen","235D ref","Decoupled","v0.5 residual","v0.5 combo","v0.6 PPO"],rotation=20,ha="right")
    ax.set_ylim(0,16);ax.set_title("A | Same-seed six-arm terrain test",loc="left",fontweight="bold")
    ax.set_ylabel("Episodes / 15 per arm");ax.legend(frameon=False,ncol=4,fontsize=8,loc="upper center")
    ax=axs[0,1];arms2=("source_pd_direct","teacher","student")
    vals=[stu["test"][k]["summary"]["all"]["success"] for k in arms2]
    ax.bar(np.arange(3),vals,color=[colors[3],colors[2],colors[0]],width=.6)
    for i,v in enumerate(vals):ax.text(i,v+.5,f"{v}/24",ha="center",fontweight="bold")
    ax.set_xticks(np.arange(3),["Direct stand","External PPO","BC student"]);ax.set_ylim(0,27)
    ax.set_ylabel("Stable full-side recovery");ax.set_title("B | New student test, same PD",loc="left",fontweight="bold")
    ax=axs[1,0];curves=stu["curves"];steps=np.cumsum([d["updates"] for d in curves]);loss=[d["loss"] for d in curves]
    ax.semilogy(steps,loss,color=colors[0],lw=2);b=sum(r["updates"] for r in curves if r["phase"]=="BC")
    ax.axvline(b,color=colors[2],ls="--",label="Selected BC checkpoint");ax.set_xlabel("Gradient updates");ax.set_ylabel("MSE (log scale)");ax.set_title("C | Actual BC + DAgger training",loc="left",fontweight="bold");ax.legend(frameon=False)
    ax=axs[1,1];x=np.arange(2);a=[hand["arms"][k]["summary"]["all"]["handoff_success"] for k in ("frozen","terrain")]
    b=[hand["arms"][k]["summary"]["strip"]["handoff_success"] for k in ("frozen","terrain")]
    ax.bar(x-.16,a,width=.32,color=colors[0],label="All (16)");ax.bar(x+.16,b,width=.32,color=colors[2],label="Raised strip (8)")
    for i,(va,vb) in enumerate(zip(a,b)):ax.text(i-.16,va+.25,f"{va}/16",ha="center");ax.text(i+.16,vb+.25,f"{vb}/8",ha="center")
    ax.set_ylim(0,17);ax.set_xticks(x,["45D frozen gait","235D terrain gait"]);ax.set_ylabel("Recovery→3 s forward gait");ax.set_title("D | Same student recovered state",loc="left",fontweight="bold");ax.legend(frameon=False)
    fig.suptitle("Go2 v0.6 | Native simulation evidence\nSeparate cohorts; no real-robot or safety claim",fontsize=15,fontweight="bold",color="#182433")
    fig.savefig(out,bbox_inches="tight",metadata={"Date":None})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);run(p.parse_args().output)
