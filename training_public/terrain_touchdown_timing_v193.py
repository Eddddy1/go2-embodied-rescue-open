# SPDX-License-Identifier: Apache-2.0
"""Archive-only diagnostic for late support, no new dynamics or training."""
import argparse,hashlib,json,lzma
from pathlib import Path
import numpy as np
DT=.002
PERIOD=.024
RADIUS=.022
OTHER=(0,2,3)
SUPPORT_N=1.
MIN_STREAK=3

def stable_other(ground,top,side):
    return bool(all(ground[i]+top[i]>SUPPORT_N and side[i]<=SUPPORT_N for i in OTHER))

def wait_grade(history,clearance,other_streak,far_edge,erosion):
    """A bounded, measured wait, not proof future contact. Only actual load,
    known terrain, recent finite-difference foot center and current geometry.
    """
    reason=[]
    if len(history)<MIN_STREAK:
        return dict(admitted=False,reason=["missing native history"],eta_s=None)
    tail=history[-MIN_STREAK:];a,b=tail[-2:]
    if any(y["step"]!=x["step"]+1 for x,y in zip(tail,tail[1:])):reason.append("noncontiguous")
    if not clearance:reason.append("geometry")
    if other_streak<MIN_STREAK or not all(stable_other(row["ground"],row["top"],row["side"]) for row in tail):reason.append("other support")
    z=float(b["fr_center"][2]);v=(z-float(a["fr_center"][2]))/DT;gap=max(z-RADIUS,0.)
    if not np.isfinite([*b["fr_center"],z,v]).all():reason.append("nonfinite")
    if b["fr_center"][0]<far_edge+erosion:reason.append("edge")
    already_touching=b["ground"][1]>SUPPORT_N
    eta=0. if already_touching else gap/max(-v,1e-12)
    # 3 consecutive physical samples are reserved in the one-stage wait;
    # the simple extrapolation is only an admission bound, not physical truth.
    if not already_touching and v>=0.:reason.append("not descending")
    if eta+MIN_STREAK*DT>PERIOD:reason.append("time")
    return dict(admitted=not reason,reason=reason,eta_s=float(eta),fr_z_m=z,fr_vz_mps=float(v),
        gap_m=float(gap),actual_ground_N=float(b["ground"][1]),other_loads_N=[float(b["ground"][i]+b["top"][i]) for i in OTHER],
        stable_tail=all(stable_other(row["ground"],row["top"],row["side"]) for row in tail))

def read(p):
    return json.loads(lzma.decompress(p.read_bytes()))

def analyze(path):
    r=read(path);cx,cy,hx,hy,h=r["contract"]["strip"]
    assert h==.09
    g=next(x for x in r["overlap_receipts"] if x["crossing"]==["FR_foot"] and x["rejected"])
    deadline=g["stage"];assert deadline==g["boundary"]+5
    rows=[a for a in r["entry_tracking"] if (g["boundary"]-4)*12<a["step"]<=deadline*12]
    hist=[dict(step=x["step"],fr_center=x["feet"][1],ground=x["ground"],top=x["top"],side=x["side"]) for x in rows]
    assert hist[-1]["step"]==deadline*12
    q=wait_grade(hist,g["certified_clearance"],g["streak"][2],cx+hx,r["contract"]["erosion_m"])
    load=[x["ground"][1] for x in hist]
    return dict(source=path.name,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seed=r["seed"],domain=r["domain"],pose=r["pose"],
        variant=r["variant"],boundary=g["boundary"],deadline=deadline,fr_actual_streak=g["streak"][1],other_incoming_streak=g["streak"][2],
        fr_certified=g["certified_clearance"],fr_edge_m=g["edge_exact_min"]["FR_foot"],total_load_samples=sum(x>SUPPORT_N for x in load),
        zero_load_samples=sum(x<=SUPPORT_N for x in load),max_fr_floor_load_N=max(load),actual_last_12=hist[-12:],wait_grade=q)

def summary(rows):
    return dict(n=len(rows),fr_no_load=sum(x["total_load_samples"]==0 for x in rows),fr_sample_counts=[x["total_load_samples"] for x in rows],
        actual_support=sum(x["fr_actual_streak"]>=MIN_STREAK for x in rows),certified=sum(x["fr_certified"] for x in rows),
        candidate_wait_admitted=sum(x["wait_grade"]["admitted"] for x in rows),
        eta_range_s=[min(x["wait_grade"]["eta_s"] for x in rows),max(x["wait_grade"]["eta_s"] for x in rows)],
        z_range_m=[min(x["wait_grade"]["fr_z_m"] for x in rows),max(x["wait_grade"]["fr_z_m"] for x in rows)],
        v_range_mps=[min(x["wait_grade"]["fr_vz_mps"] for x in rows),max(x["wait_grade"]["fr_vz_mps"] for x in rows)])

def main():
    p=argparse.ArgumentParser()
    for n in ("design","test","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    result={}
    for split,path in (("design",a.design),("heldout",a.test)):
        for mode in ("endpoint","oracle_selector"):
            rows=[analyze(x) for x in sorted(path.glob(f"*_{mode}.json.xz"))]
            key=f"{split}_{mode}";result[key]=summary(rows)|{"rows":rows}
            print(key,json.dumps(summary(rows)),flush=True)
    (a.out/"archive_timing.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
