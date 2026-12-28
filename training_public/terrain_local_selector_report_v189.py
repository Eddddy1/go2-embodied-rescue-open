# SPDX-License-Identifier: Apache-2.0
"""Archive-only results plot; no new simulator or measurement."""
import argparse,json
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--evidence",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d=json.loads((a.evidence/"terrain_v187_damping"/"summary.json").read_text())["heldout"]["metrics"]
    t=json.loads((a.evidence/"terrain_v189_test"/"summary.json").read_text())
    par=json.loads((a.evidence/"terrain_v189_parity"/"summary.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(1,3,figsize=(13.3,4.6),gridspec_kw={"width_ratios":[1.1,1.2,1]})
    fig.patch.set_facecolor("#f7f9fc")
    for z in ax:z.set_facecolor("#f7f9fc");z.grid(axis="y",alpha=.19)
    fig.suptitle("Go2 v187–189 | Dynamics-aware local touchdown correction",x=.05,y=.972,ha="left",fontsize=17,weight="bold",color="#183146")
    fig.text(.05,.885,"Exact simulator oracle improves conditional prediction and foot descent; strict 9 cm transfer still fails.",color="#52667a",fontsize=10.5)
    keys=["ssqp_end","pd_proxy_damping","pd_native"]
    v=[d[k]["fr_v_error"] for k in keys]
    ax[0].bar([0,1,2],v,color=["#8ca1b2","#d08b53","#368b9a"],width=.66)
    ax[0].set_xticks([0,1,2],["SSQP\nendpoint","Proxy\ndamping .1","Native\ndamping 2"])
    ax[0].set_ylim(0,21)
    for i,x in enumerate(v):ax[0].text(i,x+.65,f"{x:.2f}" if i<2 else "<1e-9",ha="center",weight="bold")
    ax[0].set_title("01 | 24 ms FR-calf prediction",loc="left",fontsize=11,weight="bold")
    ax[0].set_ylabel("Median absolute end-speed error (rad/s)\n16 held-out history stages")
    colors={"nominal":"#1a7f85","low_friction":"#5472ae","high_mass":"#b16d49","combined":"#806a9f"}
    # Each independently audited actual physical transfer receipt.
    for item in t["paired"]:
        old=next(z for z in t["rows"] if z["seed"]==item["seed"] and z["pose"]==item["pose"] and z["variant"]=="endpoint")
        new=next(z for z in t["rows"] if z["seed"]==item["seed"] and z["pose"]==item["pose"] and z["variant"]=="oracle_selector")
        y=[old["fr"]["actual_fr_z_m"]*1000,new["fr"]["actual_fr_z_m"]*1000]
        color=colors[item["domain"]]
        xshift=-.025 if item["pose"]=="mpc_nominal" else .025
        ax[1].plot([xshift,1+xshift],y,"o-",lw=1.5,ms=4,color=color,alpha=.78)
    ax[1].axhline(22,ls="--",color="#677986",lw=1)
    ax[1].text(-.11,22.2,"22 mm nominal sphere contact",fontsize=8,color="#677986")
    ax[1].set_xlim(-.22,1.22);ax[1].set_ylim(19,33);ax[1].set_xticks([0,1],["Original","Oracle residual"])
    ax[1].set_ylabel("Actual FR sphere center z (mm)\n8 held-out 9 cm pairs")
    ax[1].set_title("02 | Better foot descent",loc="left",fontsize=11,weight="bold")
    for i,(name,c) in enumerate(colors.items()):
        ax[1].plot([],[],color=c,label=name.replace("_"," "))
    ax[1].legend(ncol=2,loc="upper right",frameon=False,fontsize=7)
    # No transfer count inflated by predictions or endpoint proximity.
    labels=["9 cm strict","9 cm FR load","5 cm strict"]
    b=[t["variants"]["endpoint"]["strict"],t["variants"]["endpoint"]["fr_actual_support"],par["variants"]["endpoint"]["strict"]]
    n=[t["variants"]["oracle_selector"]["strict"],t["variants"]["oracle_selector"]["fr_actual_support"],par["variants"]["oracle_selector"]["strict"]]
    x=np.arange(3)
    ax[2].bar(x-.17,b,width=.33,color="#8ca1b2",label="Original")
    ax[2].bar(x+.17,n,width=.33,color="#368b9a",label="Oracle residual")
    for i,s in enumerate((b,n)):
        for j,k in enumerate(s):ax[2].text(j+(-.17 if i==0 else .17),k+.15,f"{k}/8",ha="center",fontsize=8,weight="bold")
    ax[2].set_xticks(x,labels,rotation=15);ax[2].set_ylim(0,9.5);ax[2].set_ylabel("Independently qualified runs")
    ax[2].set_title("03 | Actual contact gates",loc="left",fontsize=11,weight="bold")
    ax[2].legend(frameon=False,loc="upper left",fontsize=8)
    fig.text(.05,.035,"Simulation only • exact geometry + dynamics • physical torque cap and 3-sample support gate unchanged • not real-time qualified",fontsize=9,color="#52667a")
    fig.subplots_adjust(top=.76,bottom=.20,left=.08,right=.98,wspace=.45)
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=170,bbox_inches="tight",facecolor=fig.get_facecolor())
if __name__=="__main__":main()
