# SPDX-License-Identifier: Apache-2.0
"""Immutable archive-only measurements of executed arc episodes. No simulation."""
import argparse,gzip,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.nav_arc_probe_v178 import yaw_from_q

def read(p):return json.loads(gzip.open(p,"rt").read())
def episodes(ticks):
    groups=[]
    for k in sorted(ticks):
        if not groups or groups[-1][-1]+1!=k:groups.append([])
        groups[-1].append(k)
    return groups
def measure(data,rows):
    all_e=[];paired=[]
    for r in rows:
        if r["mode"]!="arc":continue
        b=next(x for x in rows if x["layout_seed"]==r["layout_seed"] and x["mode"]=="baseline")
        paired.append(dict(seed=r["layout_seed"],family=r["scene_family"],base_duration_s=b["duration_s"],arc_duration_s=r["duration_s"],
                           base_goal_error_m=b["goal_error_m"],arc_goal_error_m=r["goal_error_m"],base_status=b["status"],arc_status=r["status"],
                           base_turn_ticks=b["diagnosis"]["all_reasons"].get("turn",0),arc_turn_ticks=r["diagnosis"]["all_reasons"].get("turn",0),
                           arc_interventions=len(r["arc_events"]),base_path_m=b["diagnosis"]["oracle_start_path_m"],arc_path_m=r["diagnosis"]["oracle_start_path_m"]))
        with np.load(data/r["root_archive"],allow_pickle=False) as z:a=z["root"]
        for g in episodes([e["tick"] for e in r["arc_events"]]):
            first=g[0]*5;last=(g[-1]+1)*5
            # A trace may end before the last complete requested control interval.
            if last>=len(a):all_e.append(dict(seed=r["layout_seed"],ticks=len(g),complete=False));continue
            x=a[first:last+1];q=x[:,1:8];yaw=np.unwrap([yaw_from_q(i) for i in q])
            mid=(yaw[1:]+yaw[:-1])/2;d=np.diff(q[:,:2],axis=0)
            f=d[:,0]*np.cos(mid)+d[:,1]*np.sin(mid);lat=-d[:,0]*np.sin(mid)+d[:,1]*np.cos(mid)
            all_e.append(dict(seed=r["layout_seed"],ticks=len(g),complete=True,first_tick=g[0],
                              forward_m=float(f.sum()),absolute_lateral_m=float(np.abs(lat).sum()),yaw_rad=float(yaw[-1]-yaw[0]),
                              forward_m_s=float(f.sum()/(len(g)*.1))))
    complete=[x for x in all_e if x["complete"]]
    both=[x for x in paired if x["arc_status"]==x["base_status"]=="REACHED"]
    u=[x for x in paired if x["family"]=="U"]
    return dict(pairs=paired,episodes=all_e,n_episodes=len(all_e),complete_episodes=len(complete),
                episode_ticks_histogram=dict(Counter(str(x["ticks"]) for x in all_e)),
                fraction_complete_episode_forward_positive=float(np.mean([x["forward_m"]>0 for x in complete])),
                median_body_forward_m_s=float(np.median([x["forward_m_s"] for x in complete])),
                total_actual_body_forward_m=sum(x["forward_m"] for x in complete),
                complete_active_time_s=.1*sum(x["ticks"] for x in complete),
                retained_goal_duration_gain_median_s=float(np.median([x["base_duration_s"]-x["arc_duration_s"] for x in both])),
                retained_goal_count=len(both),
                u_reached_base=sum(x["base_status"]=="REACHED" for x in u),u_reached_arc=sum(x["arc_status"]=="REACHED" for x in u),
                u_turn_ticks_base=sum(x["base_turn_ticks"] for x in u),u_turn_ticks_arc=sum(x["arc_turn_ticks"] for x in u))

def plot(data,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rows=read(data/"test_rows.json.gz");seeds=[r["layout_seed"] for r in rows if r["mode"]=="baseline"]
    fig,ax=plt.subplots(3,4,figsize=(14,9),layout="constrained")
    for axes,s in zip(ax.flat,seeds):
        pair=[r for r in rows if r["layout_seed"]==s]
        b,a=pair
        for x,y,hx,hy,_ in b["obstacles"]:
            axes.add_patch(Rectangle((x-hx,y-hy),2*hx,2*hy,facecolor="#737b8c",alpha=.6))
        for r,col in zip(pair,("#6366a8","#e87935")):
            with np.load(data/r["root_archive"],allow_pickle=False) as z:xy=z["root"][:,1:3]
            axes.plot(*xy.T,color=col,lw=1.4,label=r["mode"]);axes.scatter(*xy[-1],s=15,color=col)
        axes.scatter(*b["goal"],marker="*",color="#0b8544",s=50)
        axes.set_title(f"{s} {b['scene_family']}: {b['status'][0]} → {a['status'][0]}",fontsize=10)
        axes.set_xlim(-1.5,4.3);axes.set_ylim(-2.25,2.25);axes.set_aspect("equal");axes.grid(alpha=.15)
    ax.flat[0].legend(fontsize=8,loc="upper right")
    fig.suptitle("v180 held-out native root paths — baseline vs guarded arc (R reached, T timeout)",fontsize=14)
    fig.savefig(output,dpi=130);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--plot",type=Path,required=True);a=p.parse_args()
    out={s:measure(a.data,read(a.data/f"{s}_rows.json.gz")) for s in ("development","test")}
    (a.data/"episode_analysis.json").write_text(json.dumps(out,indent=2)+"\n")
    plot(a.data,a.plot);print(json.dumps({s:{k:v for k,v in x.items() if k not in ("episodes","pairs")} for s,x in out.items()},indent=2))
if __name__=="__main__":main()
