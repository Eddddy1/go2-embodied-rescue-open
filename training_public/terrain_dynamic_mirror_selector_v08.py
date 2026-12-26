# SPDX-License-Identifier: Apache-2.0
"""Episode-static measured-state original/mirrored choice; no per-step switching."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model
from training_public import terrain_dynamic_fall_v07 as d7
from training_public.terrain_dynamic_recovery_symmetry_v07 import Reflect
from training_public.terrain_getup_frnet_transfer_v06 import extract,load as load_teacher,SHA
from training_public.terrain_dynamic_residual_v08 import recover,gate
SEEDS=list(range(80960,80980))
FEATURES=["gyro_x","gyro_y","gyro_z","gravity_x","gravity_y","gravity_z","body_vx","body_vy","body_vz"]

def features(m,state):
    rig=d7.Rig(m);rig.restore(state);o=rig.observe(np.zeros(12,np.float32));v=np.zeros(6)
    mujoco.mj_objectVelocity(m,rig.d,mujoco.mjtObj.mjOBJ_BODY,rig.base,v,1)
    return np.r_[o[:6],v[3:]].tolist()
def paired(cache,data,group,teacher):
    p=data/group;manifest=json.loads((p/"manifest.json").read_text());models={t:make_model(t,cache) for t in ("open","rubble")};rows=[];mirror=Reflect(teacher)
    with np.load(p/"states.npz",allow_pickle=False) as z:
        for i,row in enumerate(manifest["rows"]):
            if row["status"]!="DYNAMIC_FALL":
                rows.append({**row,"eligible":False,"success":False});continue
            state=z[f"state_{i}"];assert d7.digest(state)==row["state_sha256"];m=models[row["terrain"]]
            f=features(m,state);a=recover(m,state,teacher,actor=teacher);b=recover(m,state,teacher,actor=mirror)
            rows.append({**row,"eligible":True,"initial_features":f,"original":a,"reflected":b})
    return rows
def summarize(rows,rule):
    out=[]
    for r in rows:
        if not r["eligible"]:out.append(r);continue
        if rule["kind"]=="original":choice="original"
        elif rule["kind"]=="always_mirror":choice="reflected"
        else:
            value=r["initial_features"][rule["feature"]];choice="reflected" if (value>rule["threshold"])==rule["greater"] else "original"
        out.append({**{k:v for k,v in r.items() if k not in ("original","reflected")},"choice":choice,**r[choice]})
    filters={"all":lambda r:True,"left":lambda r:r["direction"]==-1,"right":lambda r:r["direction"]==1,"flat":lambda r:r["terrain"]=="open","strip":lambda r:r["terrain"]=="rubble"}
    summary={}
    for k,f in filters.items():
        a=[r for r in out if f(r)];b=[r for r in a if r["eligible"]]
        summary[k]={"attempted":len(a),"eligible":len(b),"success":sum(r["success"] for r in b),"upright":sum(r["upright"]>.94 for r in b),"mean_displacement_m":float(np.mean([r["displacement_m"] for r in b]))}
    return {"summary":summary,"trials":out}
def select(cache,data,out,teacher):
    tr=paired(cache,data,"v08_train",teacher);base={"kind":"original"};base_stats=summarize(tr,base)
    rules=[base,{"kind":"always_mirror"}]
    x=np.array([r["initial_features"] for r in tr if r["eligible"]])
    for i in range(len(FEATURES)):
        for t in np.unique(np.quantile(x[:,i],[.1,.2,.3,.4,.5,.6,.7,.8,.9])):
            for g in (True,False):rules.append({"kind":"threshold","feature":i,"name":FEATURES[i],"threshold":float(t),"greater":g})
    train=[(r,summarize(tr,r)) for r in rules]
    feasible=[q for q in train if gate(q[1],base_stats)]
    pool=feasible or train
    rule,chosen=max(pool,key=lambda q:(q[1]["summary"]["all"]["success"],min(q[1]["summary"][k]["success"] for k in ("left","right")),-q[1]["summary"]["all"]["mean_displacement_m"]))
    val=paired(cache,data,"v08_validation",teacher);val_base=summarize(val,base);val_choice=summarize(val,rule)
    report={"scope":"one static episode choice from measured initial gravity/velocity, teacher original vs sagittal mirror; training-only rule selection from 48 fresh paired train states; validation independent","features":FEATURES,"teacher_sha256":SHA,"rule":rule,"train_gate":bool(feasible),"train_pair_receipts":tr,"train_original":base_stats,"train_selected":chosen,"train_grid":[{"rule":r,"summary":s["summary"]} for r,s in train],"validation_original":val_base,"validation_selected":val_choice,"validation_pair_receipts":val,"validation_gate_passed":gate(val_choice,val_base)}
    out.mkdir(parents=True,exist_ok=False);(out/"selected.json").write_text(json.dumps(report,indent=2)+"\n")
    print("rule",rule,"train",chosen["summary"],"validation original",val_base["summary"],"selected",val_choice["summary"],"gate",report["validation_gate_passed"],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["select","generate_test","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--new-data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--temporary-npz",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);cache=ensure_assets(a.cache);extract(a.checkpoint,a.temporary_npz);teacher=load_teacher(a.temporary_npz)
    if a.mode=="select":select(cache,a.data,a.output,teacher)
    elif a.mode=="generate_test":
        d7.C["v08_mirror_test"]=SEEDS;d7.generate(cache,a.new_data,("v08_mirror_test",))
    else:
        report=json.loads((a.output/"selected.json").read_text());rows=paired(cache,a.new_data,"v08_mirror_test",teacher);base=summarize(rows,{"kind":"original"});selected=summarize(rows,report["rule"])
        report.update({"test_pair_receipts":rows,"test_original":base,"test_selected":selected,"test_always_mirror":summarize(rows,{"kind":"always_mirror"}),"test_gate_passed":gate(selected,base)})
        report["promotion_eligible"]=bool(report["validation_gate_passed"] and report["test_gate_passed"])
        print("test",base["summary"],selected["summary"],"gate",report["test_gate_passed"],flush=True);(a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":main()
