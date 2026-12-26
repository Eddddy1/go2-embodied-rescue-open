# SPDX-License-Identifier: Apache-2.0
"""Replay frozen selected train controllers and capture actual brake-entry integration state."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public import terrain_contact_brake_v11 as b
from training_public import terrain_contact_torque_brake_v11 as t
from training_public.terrain_peak_recovery_v09 import states
from training_public.terrain_dynamic_fall_v07 import digest,receipt
def main():
    p=argparse.ArgumentParser();p.add_argument("--train-data",type=Path,required=True);p.add_argument("--brake-report",type=Path,required=True);p.add_argument("--torque-report",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args()
    torch.set_num_threads(1);cache=ensure_assets(a.cache);cases,_=states(a.train_data,"v11_train");b.init(cache,cases)
    arrays={};records=[];replay={}
    for name,src,module in (("capture_point",a.brake_report,b),("contact_torque",a.torque_report,t)):
        report=json.loads(src.read_text());param=report["selected_param"];expected=next(q["result"]["trials"] for q in report["search"] if q["param"]==param)
        exact=True
        for i,(row,state) in enumerate(cases):
            if row["status"]!="DYNAMIC_FALL":continue
            sink=[];r=module.rollout(b.MODELS[row["terrain"]],state,param,capture_sink=sink)
            assert {**row,"eligible":True,**r}==expected[i],(name,i)
            for cap in sink:
                key=f"entry_{len(records)}";arrays[key]=cap["state"];arrays[key+"_origin"]=cap["origin"];arrays[key+"_prev"]=cap["previous_action"]
                records.append({"key":key,"controller":name,"seed":row["seed"],"direction":row["direction"],"terrain":row["terrain"],"control_step":cap["step"],"state_sha256":digest(cap["state"]),"origin_sha256":digest(cap["origin"]),"prev_action_sha256":digest(cap["previous_action"])})
        replay[name]={"exact_train_receipt_match":exact,"entry_count":sum(x["controller"]==name for x in records)}
    a.output.mkdir(parents=True,exist_ok=False);np.savez_compressed(a.output/"states.npz",**arrays)
    (a.output/"manifest.json").write_text(json.dumps({"scope":"captured actual native brake-entry integration states from deterministic selected train-only controller replay; no pose reset before entry; full trajectory receipts exactly match original train run","state_sha256":receipt(a.output/"states.npz"),"records":records,"replay":replay},indent=2)+"\n")
    print(replay,flush=True)
if __name__=="__main__":main()
