# SPDX-License-Identifier: Apache-2.0
"""Model/actuator interface audit; no integration steps."""
import argparse, hashlib, json
from pathlib import Path
import mujoco as mj
import numpy as np
from training_public.terrain_ssqp_flat_v115 import load_example,FILES,UPSTREAM

def describe(m):
    joint=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,i) for i in range(m.njnt)]
    motors={mj.mj_id2name(m,mj.mjtObj.mjOBJ_ACTUATOR,i):{"joint":joint[m.actuator_trnid[i,0]],"ctrlrange":m.actuator_ctrlrange[i].tolist(),"gear":m.actuator_gear[i].tolist()} for i in range(m.nu)}
    mass={mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,i):float(m.body_mass[i]) for i in range(1,m.nbody) if m.body_mass[i]>0}
    return {"nq":m.nq,"nv":m.nv,"nu":m.nu,"timestep":m.opt.timestep,"joint_names":joint,"motors":motors,"body_mass":mass,"total_mass_kg":sum(mass.values())}

def audit(root,original):
    g=load_example(root);m,d,model=g["mjmodel"],g["mjdata"],g["model"]
    d.qpos[:]=g["ssqp_to_mujoco_state"](g["init_state"])[:19]
    d.qpos[7:]+=np.linspace(-.04,.04,12);d.qvel[:]=np.linspace(-.12,.12,18)
    yaw=.35;d.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
    mj.mj_forward(m,d)
    state=np.r_[d.qpos,d.qvel]
    s=g["mujoco_to_ssqp_state"](state)
    roundtrip=float(np.max(abs(g["ssqp_to_mujoco_state"](s)-state)))
    fk={}
    for name in g["foot_names"]:
        b=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,name)
        a=np.asarray(model.forwardKinematics(s[:19],name)[0]);fk[name]={"pinocchio_xyz":a.tolist(),"mujoco_xyz":d.xpos[b].tolist(),"distance_m":float(np.linalg.norm(a-d.xpos[b]))}
    u=np.arange(1.,13.)
    mapped=g["ssqp_to_mujoco_control"](np.r_[np.zeros(6),u])[6:]
    expected=np.array([u[m.jnt_qposadr[m.actuator_trnid[i,0]]-7] for i in range(m.nu)])
    o=mj.MjModel.from_xml_path(str(original))
    model_digests={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/"examples/assets/mjcf/go2").rglob("*")) if p.is_file()}
    return dict(upstream_commit=UPSTREAM,source_digests=FILES,external_model_digests=model_digests,original_xml_digest=hashlib.sha256(original.read_bytes()).hexdigest(),
         upstream=describe(m),original=describe(o),state_roundtrip_max_error=roundtrip,foot_fk=fk,torque_mapping=mapped.tolist(),expected_by_joint=expected.tolist(),mapping_equal=bool(np.array_equal(mapped,expected)),native_steps=0)

def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path,required=True);p.add_argument("--original",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    r=audit(a.upstream.resolve(),a.original.resolve());a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
    print("Mapping",r["mapping_equal"],"roundtrip",r["state_roundtrip_max_error"],"FK", {k:v["distance_m"] for k,v in r["foot_fk"].items()})
    print("Total masses:",r["upstream"]["total_mass_kg"],r["original"]["total_mass_kg"])
if __name__=="__main__":main()
