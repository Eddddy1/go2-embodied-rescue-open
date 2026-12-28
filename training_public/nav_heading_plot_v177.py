# SPDX-License-Identifier: Apache-2.0
"""Plot actual physical navigation trajectories and paired objective receipts."""
import argparse,json
from pathlib import Path
import numpy as np
from training_public.nav_frontier_report_v177 import read
def main():
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Circle
    test=read(a.path/"test_rows.json.gz");diag=read(a.path/"diagnostic_rows.json.gz");dev=read(a.path/"development_rows.json.gz")
    cases=[(17501,diag+dev),(17521,diag+dev),(17701,test),(17717,test)]
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,(seed,rows) in zip(axs.flat,cases):
        x=next(r for r in rows if r["layout_seed"]==seed and r["mode"]=="baseline")
        y=next(r for r in rows if r["layout_seed"]==seed and r["mode"]=="candidate")
        for bx,by,hx,hy,hz in x["obstacles"]:
            ax.add_patch(Rectangle((bx-hx,by-hy),2*hx,2*hy,facecolor="#7b8999",alpha=.7,edgecolor="#43566c"))
        goal=np.asarray(x["goal"]);ax.add_patch(Circle(goal,.35,edgecolor="#42783c",facecolor="#cbeaaf",alpha=.6));ax.scatter(*goal,c="#42783c",s=16)
        for r,col,n in ((x,"#255cd1","baseline"),(y,"#df7b20","heading cost")):
            q=np.asarray([s["actual_xy"] for s in r["rows"] if s["actual_xy"] is not None])
            ax.plot(q[:,0],q[:,1],c=col,lw=2,label=f'{n}: {r["status"]}, {r["goal_error_m"]:.3f}m')
            ax.scatter(q[0,0],q[0,1],c=col,marker="o",s=28);ax.scatter(q[-1,0],q[-1,1],c=col,marker="x",s=65,lw=2)
            for i in range(0,len(q),100):ax.scatter(*q[i],c=col,s=12,alpha=.7)
        ax.set_aspect("equal");ax.set_xlim(-1.5,4.4);ax.set_ylim(-2.4,2.4)
        ax.set_xlabel("actual world X (m)");ax.set_ylabel("actual world Y (m)")
        ax.set_title(f"Scene {seed} | {x['domain']}, offline feasible U");ax.grid(alpha=.15);ax.legend(loc="lower right",fontsize=8)
    fig.suptitle("Actual native trajectories, 38 s fixed deadline | no heading-cost goal gain",fontsize=15,color="#203446")
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=160);plt.close(fig)
if __name__=="__main__":main()
