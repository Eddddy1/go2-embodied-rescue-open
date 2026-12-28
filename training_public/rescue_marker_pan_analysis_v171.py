# SPDX-License-Identifier: Apache-2.0
"""Offline comparison and fixed actual archive image illustration."""
import argparse,json,gzip
from pathlib import Path
import numpy as np
from training_public.rescue_marker_pan_report_v171 import read,summarize,static_summary

def audit(path):
    dev=read(path/"development_rows.json.gz");test=read(path/"test_rows.json.gz")
    oracle=read(path/"oracle_test_rows.json.gz")
    prior=read(path/"oracle_development_rows.json.gz")
    diag=json.loads(gzip.open(path/"static_test_pose_diagnostic.json.gz","rt").read())
    a=summarize(test);rec=[]
    for r in oracle:
        if not r["marker"]["target_present"]:continue
        ls=r["layout_seed"];d=next(x for x in test if x["layout_seed"]==ls)
        q=[c for c in r["candidates"] if c["visibility"]["actual_qualified"] and c["numeric_valid"] and not c["native_obstacle_contact"]]
        qualifying=[c for c in q if c["report"] is not None]
        row=dict(seed=ls,marker_kind=r["marker"]["marker_kind"],nav_status=d["status"],direct_grid_path_m=r["direct_grid_path_m"],
            candidate_count=len(r["candidates"]),analytic_clear_candidates=r["analytic_clear_candidates"],
            qualified_static_count=len(q),reported_static_count=len(qualifying),
            minimum_extra_grid_to_qualified_m=min((c["extra_grid_m"] for c in q),default=None),
            minimum_extra_grid_to_locked_report_m=min((c["extra_grid_m"] for c in qualifying),default=None),
            dynamic={k:next(s for s in v["scene_receipts"] if s["seed"]==ls) for k,v in a.items()})
        rec.append(row)
    rows=dev+test
    return dict(dynamic_native_attempts=len(rows),dynamic_native_steps=sum(x["physics"]["native_steps"] for x in rows),
        dynamic_numeric_valid=sum(x["physics"]["numeric_valid"] and not any(x["physics"]["warnings"]) for x in rows),
        dynamic_rgb_renders=sum(x["native_rgb_renders"] for x in rows),
        dynamic_segmentation_renders=sum(x["native_segmentation_renders"] for x in rows),
        static_primary_rgb_renders=static_summary(prior)["actual_rgb_renders"]+static_summary(oracle)["actual_rgb_renders"],
        static_primary_segmentation_renders=static_summary(prior)["actual_segmentation_renders"]+static_summary(oracle)["actual_segmentation_renders"],
        static_repeat_rgb_renders=diag["summary"]["repeated_rgb_renders"],static_repeat_segmentation_renders=diag["summary"]["repeated_segmentation_renders"],
        static_oracle_qualified_but_all_pan_never_qualified=sum(x["qualified_static_count"]>0 and not x["dynamic"]["all_6hz"]["actual_qualified"] for x in rec),
        static_oracle_report_but_all_pan_never_report=sum(x["reported_static_count"]>0 and not x["dynamic"]["all_6hz"]["report"] for x in rec),
        clear_grid_infeasible=[x["seed"] for x in rec if x["direct_grid_path_m"] is None],
        matched_scene_receipts=rec)

def montage(path,out):
    from PIL import Image,ImageDraw,ImageFont
    test=read(path/"test_rows.json.gz");oracle=read(path/"oracle_test_rows.json.gz")
    q=summarize(test)
    # Select first clear scene with static qualified viewpoint missed by all pan,
    # and first explicitly labeled pan gain, when either exists.
    a=audit(path);miss=next((x["seed"] for x in a["matched_scene_receipts"] if x["qualified_static_count"] and not x["dynamic"]["all_6hz"]["actual_qualified"]),17100)
    gain=next((s["seed"] for s,t in zip(q["front_2hz"]["scene_receipts"],q["all_6hz"]["scene_receipts"]) if s["present"] and not s["report"] and t["report"]),None)
    picks=[(miss,"static viewpoint opportunity vs unchanged trajectory")]
    if gain is not None and gain!=miss:picks.append((gain,"pan gain (explicit selected example)"))
    if len(picks)<2:picks.append((17104,"fixed first oblique scene"))
    W=960;H=310;can=Image.new("RGB",(W,H*len(picks)+64),"#f3f5f7");d=ImageDraw.Draw(can)
    try:font=ImageFont.truetype("DejaVuSans.ttf",15);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20)
    except OSError:font=ImageFont.load_default();title=font
    d.text((12,10),"Actual native RGB: front vs pan vs static known-map viewpoint",fill="#172d41",font=title)
    d.text((12,37),"Instrumented simulated marker; static oracle is not an executed route.",fill="#42596a",font=font)
    for idx,(seed,label) in enumerate(picks):
        y=64+idx*H;r=next(r for r in test if r["layout_seed"]==seed);o=next(r for r in oracle if r["layout_seed"]==seed)
        d.text((5,y+2),f"Scene {seed} | {label} | physical {r['status']}",fill="#172d41",font=font)
        with np.load(path/r["sample_archive"],allow_pickle=False) as z:
            frames={(f["tick"],f["view"]):f for f in r["frames"]}
            for j,target_view in enumerate(("front","side")):
                ids=[i for i,v in enumerate(z["views"]) if (str(v)=="front")== (target_view=="front")]
                best=max(ids,key=lambda k: (bool(frames[(int(z["ticks"][k]),str(z["views"][k]))]["report"]),frames[(int(z["ticks"][k]),str(z["views"][k]))]["visible_pixels"]))
                tick=int(z["ticks"][best]);view=str(z["views"][best]);f=frames[tick,view]
                can.paste(Image.fromarray(z["rgb"][best]),(j*320,y+26))
                d.text((j*320+4,y+269),f"{view} t={tick/10:.1f}s | report={bool(f['report'])}",fill="#1c435f",font=font)
                d.text((j*320+4,y+286),f"visible={f['visible_pixels']}px; qualified={f['visibility']['actual_qualified']}",fill="#42596a",font=font)
        if o.get("sample_archive"):
            with np.load(path/o["sample_archive"],allow_pickle=False) as z:
                best=max(range(len(z["indices"])),key=lambda k: (bool(o["candidates"][int(z["indices"][k])]["report"]),o["candidates"][int(z["indices"][k])]["visible_pixels"]))
                c=o["candidates"][int(z["indices"][best])]
                can.paste(Image.fromarray(z["rgb"][best]),(640,y+26))
                d.text((644,y+269),f"Static oracle #{int(z['indices'][best])} | report={bool(c['report'])}",fill="#1c435f",font=font)
                d.text((644,y+286),f"extra grid={c['extra_grid_m']:.2f}m; qualified={c['visibility']['actual_qualified']}",fill="#42596a",font=font)
        else:d.text((650,y+100),"No feasible grid route",fill="#1c435f",font=font)
    out.parent.mkdir(parents=True,exist_ok=True);can.save(out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--montage",type=Path);a=p.parse_args()
    q=audit(a.path);(a.path/"combined_opportunity_audit.json").write_text(json.dumps(q,indent=2)+"\n")
    if a.montage:montage(a.path,a.montage)
    print({k:v for k,v in q.items() if k!="matched_scene_receipts"},flush=True)
