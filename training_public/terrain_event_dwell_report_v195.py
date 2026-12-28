# SPDX-License-Identifier: Apache-2.0
"""Archive-only stage-release and physical outcome figure."""
import argparse,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument("--evidence",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t=json.loads((a.evidence/"terrain_v195_test"/"summary.json").read_text())
    par=json.loads((a.evidence/"terrain_v195_parity"/"summary.json").read_text())
    old=t["variants"]["endpoint"];new=t["variants"]["planned_dwell"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(1,3,figsize=(13,4.8),gridspec_kw={"width_ratios":[1.15,1.15,1.]})
    fig.patch.set_facecolor("#f7f9fc")
    for z in ax:z.set_facecolor("#f7f9fc");z.grid(axis="y",alpha=.18)
    fig.suptitle("Go2 v193–195 | Measured-support replanning dwell",x=.05,y=.97,ha="left",fontsize=17,weight="bold",color="#183146")
    fig.text(.05,.88,"One reserved 24 ms stage; +5→+6 local deadline, unchanged 6.72 s and actual support/clearance thresholds.",color="#52667a",fontsize=10.5)
    labels=["FL","FR","RR","RL"];x=np.arange(4)
    o=[old["actual_release_by_leg"][n+"_foot"] for n in labels];n=[new["actual_release_by_leg"][k+"_foot"] for k in labels]
    ax[0].bar(x-.17,o,width=.33,color="#8ca1b2",label="Endpoint");ax[0].bar(x+.17,n,width=.33,color="#368b9a",label="Planned dwell")
    for i,arr in enumerate((o,n)):
        for j,k in enumerate(arr):ax[0].text(j+(-.17 if i==0 else .17),k+.15,f"{k}/8",ha="center",fontsize=8,weight="bold")
    ax[0].set_xticks(x,labels);ax[0].set_ylim(0,9.8);ax[0].set_ylabel("Actual certified transfer releases in 8 runs")
    ax[0].set_title("01 | True stage progress",loc="left",fontsize=11,weight="bold");ax[0].legend(frameon=False,fontsize=8)
    # Actual FR support streak at each stage release or rejection. Original failed
    # in all 8 before RR; do not report RR count as a reached-stage success rate.
    data=[r for r in t["rows"] if r["variant"]=="planned_dwell"]
    colors={"nominal":"#1a7f85","low_friction":"#5472ae","high_mass":"#b16d49","combined":"#806a9f"}
    for i,r in enumerate(sorted(data,key=lambda z:(z["seed"],z["pose"]))):
        fr=r["fr"]["streak"]["FR_foot"];rl=next(d["streak"]["RL_foot"] for d in r["decisions"] if d["crossing"]==["RL_foot"])
        c=colors[r["domain"]];ax[1].plot([i,i],[rl,fr],color=c,alpha=.25)
        ax[1].scatter(i,fr,s=38,color=c,marker="o");ax[1].scatter(i,rl,s=40,color=c,marker="s")
    ax[1].axhline(3,ls="--",color="#657886",lw=1.3);ax[1].text(7.4,3.2,"3 samples",ha="right",fontsize=8,color="#657886")
    ax[1].set_xticks(range(8),["N1","N2","LF1","LF2","HM1","HM2","C1","C2"],fontsize=8)
    ax[1].set_ylabel("Consecutive actual >1 N native samples")
    ax[1].set_title("02 | FR passes, RL remains",loc="left",fontsize=11,weight="bold")
    ax[1].scatter([],[],color="#333",marker="o",label="FR at release");ax[1].scatter([],[],color="#333",marker="s",label="RL at decision")
    ax[1].legend(frameon=False,fontsize=8)
    b=[old["strict"],par["variants"]["endpoint"]["strict"]];n=[new["strict"],par["variants"]["planned_dwell"]["strict"]]
    x=np.arange(2);ax[2].bar(x-.17,b,width=.33,color="#8ca1b2");ax[2].bar(x+.17,n,width=.33,color="#368b9a")
    for i,arr in enumerate((b,n)):
        for j,k in enumerate(arr):ax[2].text(j+(-.17 if i==0 else .17),k+.15,f"{k}/8",ha="center",fontsize=8,weight="bold")
    ax[2].set_xticks(x,["9 cm strict","5 cm strict"]);ax[2].set_ylim(0,9.8);ax[2].set_ylabel("Strict independently qualified runs")
    ax[2].set_title("03 | Actual endpoint",loc="left",fontsize=11,weight="bold")
    fig.text(.05,.035,"Known simulated fixture only • original torque cap & three-sample gate • no full-course or hardware claim • not real-time qualified",fontsize=9,color="#52667a")
    fig.subplots_adjust(top=.75,bottom=.18,left=.07,right=.98,wspace=.45)
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=165,bbox_inches="tight",facecolor=fig.get_facecolor())

if __name__=="__main__":main()
