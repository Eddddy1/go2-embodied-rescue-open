# SPDX-License-Identifier: Apache-2.0
"""Four-foot measured support and reserve rules; known simulated fixture."""
import argparse,hashlib,json,lzma
from pathlib import Path
import numpy as np
LEGS=("FL_foot","FR_foot","RL_foot","RR_foot")
DT=.002;PERIOD=.024;RADIUS=.022;MIN_STREAK=3;MAX_REALIZED_DWELLS=2;RESERVE_LEAD=6

def contiguous_tail(rows,n=MIN_STREAK):
    a=rows[-n:];return len(a)==n and all(y["step"]==x["step"]+1 for x,y in zip(a,a[1:]))
def expected_load(row,name,height):
    j=LEGS.index(name);p=row["planes"][j]
    return 0. if p is None else float(row["top"][j] if p>height/2 else row["ground"][j])
def stable_on_plan(row,names,height):
    return all(expected_load(row,name,height)>1. and row["side"][LEGS.index(name)]<=1. for name in names)
def reserve_grade(rows,incoming,height,prior_released,remaining):
    outgoing=tuple(n for n in LEGS if n not in incoming);contiguous=contiguous_tail(rows)
    stable=contiguous and all(stable_on_plan(row,outgoing,height) for row in rows[-MIN_STREAK:])
    return dict(admitted=bool(stable and prior_released and remaining>0 and len(outgoing)==2),outgoing=list(outgoing),
      contiguous=contiguous,actual_planned_support=bool(stable),prior_released=bool(prior_released),remaining=int(remaining))
def patch_admits(target,center,near,far,height,erosion):
    if target[2]>height/2:return bool(near+erosion<=target[0]<=far-erosion and near+erosion<=center[0]<=far-erosion)
    if target[0]<=near-erosion:return bool(center[0]<=near-erosion)
    if target[0]>=far+erosion:return bool(center[0]>=far+erosion)
    return False
def wait_grade(rows,incoming,streaks,targets,clearance,near,far,height,erosion,remaining):
    missing=[n for n in incoming if int(streaks[LEGS.index(n)])<MIN_STREAK];reason=[]
    if remaining<=0:reason.append("global budget exhausted")
    if len(missing)!=1:reason.append("need exactly one missing incoming leg")
    if not clearance:reason.append("geometry")
    if not contiguous_tail(rows):reason.append("missing contiguous history")
    if len(missing)!=1 or not contiguous_tail(rows):
        return dict(admitted=False,reason=reason,missing=None if len(missing)!=1 else missing[0],remaining=int(remaining))
    n=missing[0];j=LEGS.index(n);others=tuple(x for x in LEGS if x!=n);a,b=rows[-2:]
    stable=all(stable_on_plan(row,others,height) for row in rows[-MIN_STREAK:])
    if not stable:reason.append("other planned support")
    target=targets[n];center=b["feet"][j];expected=height if target[2]>height/2 else 0.
    gap=max(float(center[2])-expected-RADIUS,0.);vz=(float(center[2])-float(a["feet"][j][2]))/DT
    load=float(b["top"][j] if expected else b["ground"][j]);already=load>1.
    if not np.isfinite([*center,*target,vz,load]).all():reason.append("nonfinite")
    if not patch_admits(target,center,near,far,height,erosion):reason.append("landing patch")
    if b["side"][j]>1.:reason.append("missing foot side")
    if not already and vz>=0.:reason.append("not descending")
    eta=0. if already else gap/max(-vz,1e-12)
    if eta+MIN_STREAK*DT>PERIOD:reason.append("time")
    return dict(admitted=not reason,reason=reason,missing=n,other=list(others),remaining=int(remaining),eta_s=float(eta),
      loaded_now=already,actual_load_N=load,center=center,vz_mps=float(vz),gap_m=float(gap),
      actual_other_loads_N={name:expected_load(b,name,height) for name in others},stable_tail=stable)
def risk_grade(*args):
    """At b+4 reserve only anticipated late load; one native sampling margin.
    The old b+5 actual wait gate and b+6 physical release remain unchanged."""
    g=wait_grade(*args);eta=g.get("eta_s")
    predicted=None if eta is None else eta+MIN_STREAK*DT+DT
    eligible=bool(eta is not None and not g["loaded_now"] and all(x=="time" for x in g["reason"])
                  and PERIOD<predicted<=2*PERIOD)
    return dict(admitted=eligible,estimated_period_s=predicted,measurement_grade=g)
def unpack(p):return json.loads(lzma.decompress(p.read_bytes()))
def archive_row(a,plans,step):
    i=int(np.flatnonzero(a["steps"]==step)[0]);s=(step-1)//12;plan=plans[s]["current"]
    return dict(step=int(step),stage=int(s),ground=a["loads"][i,:,0].tolist(),top=a["loads"][i,:,1].tolist(),side=a["loads"][i,:,2].tolist(),
      feet=a["feet"][i].tolist(),planes=[None if plan[n]["swing"] else plan[n]["plane"] for n in LEGS])
def archive_case(p):
    r=unpack(p);a=np.load(p.parent/r["all_leg_trace_file"]);plans={x["stage"]:x for x in r["all_leg_trace_meta"]["plans"]}
    cx,cy,hx,hy,h=r["contract"]["strip"];args=(cx-hx,cx+hx,h,r["contract"]["erosion_m"],MAX_REALIZED_DWELLS)
    ev=[]
    for g in r["overlap_receipts"]:
        if not (g["actual_release"] is not None or g["rejected"]):continue
        b=g["boundary"];stage=g["stage"];incoming=g["incoming"];targets={n:plans[b-1]["swing_targets"][n][1] for n in incoming}
        decision=[archive_row(a,plans,k) for k in range(stage*12-11,stage*12+1)]
        old=next((x for x in r["overlap_receipts"] if x["boundary"]==b and x["stage"]==b+5),None)
        old4=next((x for x in r["overlap_receipts"] if x["boundary"]==b and x["stage"]==b+4),None)
        grade=None;rg=None;old_tail=[];tail4=[];old_streak=None
        if old:
            old_tail=[archive_row(a,plans,k) for k in range((b+5)*12-11,(b+5)*12+1)];old_streak=old["streak"]
            if not old["support"]:grade=wait_grade(old_tail,incoming,old_streak,targets,old["certified_clearance"],*args)
        if old4:
            tail4=[archive_row(a,plans,k) for k in range((b+4)*12-2,(b+4)*12+1)]
            if not old4["support"]:rg=risk_grade(tail4,incoming,old4["streak"],targets,old4["certified_clearance"],*args)
        ev.append(dict(boundary=b,stage=stage,crossing=g["crossing"],incoming=incoming,actual_release=g["actual_release"],
          actual_support=g["support"],clearance=g["certified_clearance"],streak=g["streak"],old_b5_streak=old_streak,old_b5_grade=grade,
          old_b4_risk=rg,targets=targets,actual_old_b4_tail=tail4,actual_old_b5_tail=old_tail,actual_decision_tail=decision))
    return dict(source=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),trace_sha256=hashlib.sha256((p.parent/r["all_leg_trace_file"]).read_bytes()).hexdigest(),
      seed=r["seed"],pose=r["pose"],domain=r["domain"],variant=r["variant"],shape=r["shape"],qualified=r["qualified"],events=ev)
def summarize(rows):
    events=[x for r in rows for x in r["events"]];out={}
    for n in LEGS:
        ev=[x for x in events if n in x["crossing"]];bad=[x for x in ev if x["old_b5_grade"] is not None]
        out[n]=dict(reached=len(ev),released=sum(x["actual_release"] is not None for x in ev),actual_support=sum(x["actual_support"] for x in ev),
          clearance=sum(x["clearance"] for x in ev),missing_at_old_deadline=len(bad),wait_admitted=sum(x["old_b5_grade"]["admitted"] for x in bad),
          observed_streaks=[x["streak"][LEGS.index(n)] for x in ev],missing_loaded_at_deadline=sum(bool(x["old_b5_grade"].get("loaded_now")) for x in bad),
          late_risk_count=sum(bool(x["old_b4_risk"] and x["old_b4_risk"]["admitted"]) for x in ev))
    return dict(n=len(rows),strict=sum(r["qualified"] for r in rows),legs=out)
def main():
    p=argparse.ArgumentParser()
    for n in ("design","test","parity","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);result={}
    for split,path in (("design",a.design),("heldout",a.test),("parity",a.parity)):
        for mode in ("endpoint","planned_dwell"):
            rows=[archive_case(x) for x in sorted(path.glob(f"*_{mode}.json.xz"))];key=f"{split}_{mode}"
            result[key]=summarize(rows)|{"rows":rows};print(key,json.dumps(summarize(rows)),flush=True)
    (a.out/"all_four_archive.json.xz").write_bytes(lzma.compress(json.dumps(result,separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
