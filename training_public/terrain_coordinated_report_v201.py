# SPDX-License-Identifier: Apache-2.0
"""Archive-only contact scheduling results plot."""
import argparse,json
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument("--evidence",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def read(d):return json.loads((a.evidence/d/"summary.json").read_text())
    A=read("terrain_v200_design");B=read("terrain_v200_late_design");T=read("terrain_v201_test");P=read("terrain_v201_parity")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(1,3,figsize=(13.1,4.7),gridspec_kw={"width_ratios":[1.15,1.25,1.]})
    fig.patch.set_facecolor("#f7f9fc")
    for z in ax:z.set_facecolor("#f7f9fc");z.grid(axis="y",alpha=.18)
    fig.suptitle("Go2 v199–201 | Coordinated contact timing: negative qualification",x=.05,y=.97,ha="left",fontsize=17,weight="bold",color="#183146")
    fig.text(.05,.88,"Early A consumes waits; late B reaches incoming support but loses outgoing RR load. Physical gates remain strict.",color="#52667a",fontsize=10.5)
    labels=["FL","FR","RR","RL"];x=np.arange(4)
    for i,(row,name,col) in enumerate([(A["variants"]["prior_dwell"],"Prior","#8ca1b2"),(A["variants"]["coordinated"],"Early A","#d08b53"),(B["variants"]["late_risk"],"Late B","#368b9a")]):
        y=[row["actual_release_by_leg"][n+"_foot"] for n in labels];ax[0].bar(x+(i-1)*.24,y,width=.24,label=name,color=col)
        for j,k in enumerate(y):ax[0].text(j+(i-1)*.24,k+.07,str(k),ha="center",fontsize=8)
    ax[0].set_xticks(x,labels);ax[0].set_ylim(0,4.9);ax[0].set_ylabel("Actual release count / 4 matched starts");ax[0].set_title("01 | Development",loc="left",fontsize=11,weight="bold")
    ax[0].legend(frameon=False,loc="upper right",fontsize=8)
    old=T["variants"]["prior_dwell"];new=T["variants"]["late_risk"]
    q=[r for r in T["rows"] if r["variant"]=="late_risk"];stable=[r["stable_dwell_samples"] for r in q]
    # Actual count of physical substeps, not predicted stability.
    ax[1].bar(np.arange(len(q)),stable,color="#368b9a",width=.62)
    ax[1].axhline(12,ls="--",color="#657886",lw=1.25);ax[1].set_ylim(0,13.5)
    ax[1].set_ylabel("Actual stable other-foot samples / 12")
    ax[1].set_xticks(range(len(q)),["N1","N2","LF1","LF2","HM1","HM2","C1","C2"],fontsize=8)
    ax[1].set_title("02 | B held-out extra-stage proof",loc="left",fontsize=11,weight="bold")
    for j,k in enumerate(stable):ax[1].text(j,k+.2,str(k),ha="center",fontsize=8)
    b=[old["strict"],old["actual_release_by_leg"]["FR_foot"],P["variants"]["prior_dwell"]["strict"]]
    n=[new["strict"],new["actual_release_by_leg"]["FR_foot"],P["variants"]["late_risk"]["strict"]];x=np.arange(3)
    ax[2].bar(x-.17,b,width=.33,color="#8ca1b2",label="Prior")
    ax[2].bar(x+.17,n,width=.33,color="#368b9a",label="Late B")
    for i,arr in enumerate((b,n)):
        for j,k in enumerate(arr):ax[2].text(j+(-.17 if i==0 else .17),k+.15,f"{k}/8",ha="center",fontsize=8,weight="bold")
    ax[2].set_xticks(x,["9 cm strict","9 cm FR release","5 cm strict"],rotation=15)
    ax[2].set_ylim(0,9.6);ax[2].set_ylabel("Independent actual qualifications")
    ax[2].set_title("03 | Held-out & retention",loc="left",fontsize=11,weight="bold");ax[2].legend(frameon=False,fontsize=8)
    fig.text(.05,.035,"Exact known simulator geometry and native state • 6.72s overall • two-wait budget • no full-course or hardware claim",fontsize=9,color="#52667a")
    fig.subplots_adjust(top=.75,bottom=.21,left=.07,right=.98,wspace=.45)
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
if __name__=="__main__":main()
