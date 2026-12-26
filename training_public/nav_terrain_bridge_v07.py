# SPDX-License-Identifier: Apache-2.0
"""Native learned high-level GRU + terrain-aware gait bridge; fresh matched scenes."""
import argparse,json,math,os,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch,mujoco,onnxruntime as ort
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import scene_xml,policy_session
from training_public.nav_v03 import family
from training_public.nav_v01 import rollout
from training_public.nav_v02 import load
from training_public.rough_reference_v04 import fetch_reference,verify_graph

C=json.loads((ROOT/"configs/nav_terrain_bridge_v07.json").read_text())
def layout(seed):
    # Tall obstacle family identical procedural generator, but new layouts
    # with low physical strips over the traversable floor.
    boxes,goal=family(seed);rng=np.random.default_rng(seed+7700000)
    strips=[]
    for x in (0.8,1.75,2.75):
        strips.append([x+rng.uniform(-.08,.08),rng.uniform(-.12,.12),rng.uniform(.15,.25),
                       rng.uniform(.70,1.12),rng.uniform(.025,.050),rng.uniform(-.14,.14)])
    return boxes,goal,np.asarray(strips)
def make_model(cache,seed):
    boxes,goal,strips=layout(seed)
    xml=scene_xml("open").replace('pos="3.6 0 .008"',f'pos="{goal[0]} {goal[1]} .008"')
    # Downward scanner sees only floor and low traversable geometry in
    # group5; horizontal rays retain group0 tall physical obstacles. Scene
    # groups are authored semantic partitions, not learned segmentation.
    xml=xml.replace('name="floor" type="plane"','name="floor" group="5" type="plane"')
    tall="".join(f'<geom name="obstacle_{i}" type="box" group="0" pos="{x} {y} {hz}" size="{hx} {hy} {hz}" quat="{math.cos(ang/2)} 0 0 {math.sin(ang/2)}" rgba=".42 .48 .55 1" friction=".9 .01 .001"/>' for i,(x,y,hx,hy,hz,ang) in enumerate(boxes))
    low="".join(f'<geom name="terrain_{i}" type="box" group="5" pos="{x} {y} {hz}" size="{hx} {hy} {hz}" quat="{math.cos(ang/2)} 0 0 {math.sin(ang/2)}" rgba=".57 .41 .27 1" friction=".9 .01 .001"/>' for i,(x,y,hx,hy,hz,ang) in enumerate(strips))
    xml=xml.replace("</worldbody>",tall+low+"</worldbody>")
    p=cache/"go2"/f"nav_terrain_bridge_v07_{seed}.xml";tmp=p.with_name(p.name+f".{os.getpid()}.tmp");tmp.write_text(xml);os.replace(tmp,p)
    m=mujoco.MjModel.from_xml_path(str(p));digest=hashlib.sha256(xml.encode()).hexdigest()
    return m,goal,digest,boxes,strips
def worker(task):
    cache,ref,layout_seed,robot_seed,arm=task
    torch.set_num_threads(1)
    m,goal,digest,boxes,strips=make_model(cache,layout_seed)
    ppo=policy_session(cache);terrain=None
    if arm.endswith("terrain"):
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        terrain=ort.InferenceSession(str(ref),sess_options=opts,providers=["CPUExecutionProvider"])
    if arm.startswith("gru"):
        method="continuous_raw";net=load(ROOT/"models/nav_v03_dagger.npz")
    else:
        method="heuristic";net=None
    row=rollout(m,ppo,None,f"nav_terrain_v07_{layout_seed}",robot_seed,method,continuous_model=net,
                range_noise_m=C["range_noise_m"],range_dropout=C["range_dropout"],goal_override=goal,
                start_offset_m=C["initial_offset_m"],initial_yaw_range=C["initial_yaw_range_rad"],timeout_s=C["timeout_s"],terrain_policy=terrain)
    return {**row,"arm":arm,"layout_seed":layout_seed,"family":layout_seed%4,"scene_sha256":digest,"goal":goal.tolist(),"boxes":boxes.tolist(),"strips":strips.tolist()}
def summarize(rows):
    statuses=("REACHED","FALL","OBSTACLE_CONTACT","OUT_OF_BOUNDS","TIMEOUT")
    return {str(f):{k:sum(r["status"]==k for r in rows if f=="all" or r["family"]==f) for k in statuses} for f in ("all",0,1,2,3)}
def run(out,cache,ref):
    if out.exists():raise FileExistsError(out)
    cache=ensure_assets(cache);ref=fetch_reference(ref);verify_graph(ref)
    rep={"scope":"full learned high-level-to-gait simulated route; integrated ideal velocity/yaw odometry and horizontal rays, semantic geom groups; no ground truth map fed to high-level, no recovery, no real robot","config":C,"arms":{}}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for arm in C["arms"]:
            rows=list(pool.map(worker,[(cache,ref,l,s,arm) for l in C["layout_seeds"] for s in C["robot_seeds"]]))
            rep["arms"][arm]={"metrics":summarize(rows),"trials":rows};print(arm,summarize(rows),flush=True)
            out.write_text(json.dumps(rep,indent=2)+"\n")
    refdig={(r["layout_seed"],r["seed"]):r["scene_sha256"] for r in rep["arms"]["gru_frozen"]["trials"]}
    for a in rep["arms"].values():assert all(refdig[(r["layout_seed"],r["seed"])]==r["scene_sha256"] for r in a["trials"])
    rep["paired_xml_verified"]=True;out.write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    a=p.parse_args();run(a.output,a.cache,a.reference_cache)
