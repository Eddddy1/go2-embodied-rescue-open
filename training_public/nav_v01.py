# SPDX-License-Identifier: Apache-2.0
"""Public goal-conditioned recurrent navigation with no layout input at inference.

Train with procedurally generated local range/goal sequences labelled by an
inflated-grid shortest-path expert. Evaluate in actual MuJoCo using simulated
range rays and integrated odometry, frozen public PPO locomotion, and separate
ground truth only to score success. No DDS or real hardware transport.
"""
import argparse
import heapq
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import policy_session,DEFAULT,NAMES,DECIMATION,DT
from benchmark.physics_benchmark import SPEC,scene_xml

CONFIG=ROOT/"configs/learned_nav_v01.json"
CFG=json.loads(CONFIG.read_text())
BOUNDS=np.array(SPEC["bounds"],float)
RES=CFG["grid_resolution_m"]
ANG=np.arange(72)*2*np.pi/72
BIN=np.linspace(-np.pi,np.pi,CFG["heading_bins"],endpoint=False)

def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi

def layout(seed):
    """Independent original scene generator. Obstacles are static axis-aligned boxes."""
    rng=np.random.default_rng(seed)
    kind=seed%4
    boxes=[]
    if kind!=0:
        # All layouts include a feasible free-space path around finite barriers.
        x=rng.uniform(1.05,1.65);y=rng.uniform(-.45,.45)
        boxes.append([x,y,rng.uniform(.12,.20),rng.uniform(.36,.72),.25])
    if kind in (2,3):
        x=rng.uniform(2.25,2.7);y=rng.uniform(-.65,.65)
        boxes.append([x,y,rng.uniform(.12,.19),rng.uniform(.35,.62),.25])
    return np.asarray(boxes,dtype=float).reshape(-1,5)

def local_features(ranges,position,yaw,goal):
    delta=np.asarray(goal)-position;c,s=math.cos(yaw),math.sin(yaw)
    body=np.array([c*delta[0]+s*delta[1],-s*delta[0]+c*delta[1]])
    return np.r_[np.clip(ranges/4.,0,1),np.clip(body/5.,-1.5,1.5),min(np.linalg.norm(delta)/5.,1.5)].astype(np.float32)

def rays_analytic(boxes,pos,yaw):
    origin=pos+CFG["sensor_origin_forward_m"]*np.array([math.cos(yaw),math.sin(yaw)])
    ray=np.stack([np.cos(ANG+yaw),np.sin(ANG+yaw)],axis=1)
    dist=np.full(72,CFG["ray_range_m"])
    if not len(boxes):return dist
    lo=boxes[:,:2]-boxes[:,2:4];hi=boxes[:,:2]+boxes[:,2:4]
    for lower,upper in zip(lo,hi):
        with np.errstate(divide="ignore",invalid="ignore"):
            t0=(lower-origin)/ray;t1=(upper-origin)/ray
        zero=np.abs(ray)<1e-10
        in_slab=(origin>=lower)&(origin<=upper)
        tmin=np.minimum(t0,t1);tmax=np.maximum(t0,t1)
        tmin=np.where(zero,-np.inf,tmin);tmax=np.where(zero,np.inf,tmax)
        near=tmin.max(axis=1);far=tmax.min(axis=1)
        legal=(far>=np.maximum(near,0))&~np.any(zero&~in_slab,axis=1)
        hit=np.where(legal,np.maximum(near,0.),np.inf)
        dist=np.minimum(dist,hit)
    return dist

def grid(boxes):
    xmin,xmax,ymin,ymax=BOUNDS
    nx=int(round((xmax-xmin)/RES));ny=int(round((ymax-ymin)/RES))
    x=xmin+(np.arange(nx)+.5)*RES;y=ymin+(np.arange(ny)+.5)*RES
    X,Y=np.meshgrid(x,y)
    clear=CFG["oracle_clearance_m"]
    blocked=(X<xmin+clear)|(X>xmax-clear)|(Y<ymin+clear)|(Y>ymax-clear)
    for bx,by,hx,hy,_ in boxes:
        # Euclidean distance to an axis-aligned closed box.
        dist=np.hypot(np.maximum(np.abs(X-bx)-hx,0),np.maximum(np.abs(Y-by)-hy,0))
        blocked|=(dist<=clear+.05)
    return blocked

def cell(pos):
    return int(np.floor((pos[1]-BOUNDS[2])/RES)),int(np.floor((pos[0]-BOUNDS[0])/RES))
def point(cellid):
    y,x=cellid;return np.array([BOUNDS[0]+(x+.5)*RES,BOUNDS[2]+(y+.5)*RES])

def expert_field(boxes,goal):
    blocked=grid(boxes);ny,nx=blocked.shape
    dist=np.full((ny,nx),np.inf);next_step=np.full((ny,nx,2),-1,np.int16);g=cell(goal)
    if not(0<=g[0]<ny and 0<=g[1]<nx) or blocked[g]:return dist,next_step
    dist[g]=0;next_step[g]=g;q=[(0.,g[0],g[1])]
    moves=[(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    while q:
        d,y,x=heapq.heappop(q)
        if d!=dist[y,x]:continue
        for dy,dx in moves:
            yy,xx=y+dy,x+dx
            if not(0<=yy<ny and 0<=xx<nx) or blocked[yy,xx]:continue
            if dy and dx and (blocked[y,xx] or blocked[yy,x]):continue
            nd=d+math.hypot(dy,dx)
            if nd<dist[yy,xx]-1e-9:
                dist[yy,xx]=nd;next_step[yy,xx]=(y,x);heapq.heappush(q,(nd,yy,xx))
    return dist,next_step

def expert_direction(pos,yaw,goal,dist,next_step):
    c=cell(pos)
    if not(0<=c[0]<dist.shape[0] and 0<=c[1]<dist.shape[1]) or not np.isfinite(dist[c]):return None
    if np.linalg.norm(goal-pos)<.37:return wrap(math.atan2(goal[1]-pos[1],goal[0]-pos[0])-yaw)
    g=cell(goal);target=c
    for _ in range(CFG["oracle_lookahead_cells"]):
        if target==g:break
        t=tuple(int(v) for v in next_step[target])
        if min(t)<0 or t==target:break
        target=t
    tar=goal if target==g else point(target)
    if np.linalg.norm(tar-pos)<1e-6:return None
    return wrap(math.atan2(tar[1]-pos[1],tar[0]-pos[0])-yaw)

def generate_layouts(seeds,seqs):
    rng=np.random.default_rng(CFG["seed"]+int(seeds[0]))
    X=[];Y=[];layout_rows=[];T=CFG["sequence_length"]
    for seed in seeds:
        boxes=layout(seed);goal=np.array([3.6,0.])
        dist,nxt=expert_field(boxes,goal)
        viable=np.argwhere(np.isfinite(dist)&(dist>3))
        made=0
        for j in range(seqs):
            # Half start/recovery states drawn throughout the reachable map, half near task start.
            p=point(viable[int(rng.integers(len(viable)))]) if j%2 else np.array([rng.uniform(-.3,.3),rng.uniform(-.7,.7)])
            yaw=float(rng.uniform(-np.pi,np.pi))
            if j%2==0:yaw=float(rng.normal(0,.5))
            xs=[];ys=[]
            for k in range(T):
                theta=expert_direction(p,yaw,goal,dist,nxt)
                if theta is None:break
                scan=rays_analytic(boxes,p,yaw)
                # range noise and random no-return are only training augmentations
                scan=np.clip(scan+rng.normal(0,.018,72),.02,4.)
                if j%4==1:scan[rng.random(72)<.035]=4.
                xs.append(local_features(scan,p,yaw,goal))
                ys.append(int(np.round((theta+np.pi)/(2*np.pi)*len(BIN)))%len(BIN))
                # teacher-state sequence with small pose errors, no learned model rollout claim
                desired=yaw+theta
                yaw=wrap(yaw+np.clip(theta,-.28,.28)+rng.normal(0,.012))
                nxtp=p+.06*np.array([math.cos(desired),math.sin(desired)])
                nc=cell(nxtp)
                if 0<=nc[0]<dist.shape[0] and 0<=nc[1]<dist.shape[1] and np.isfinite(dist[nc]):
                    p=nxtp
            if len(xs)==T:X.append(xs);Y.append(ys);made+=1
        layout_rows.append({"layout_seed":seed,"sequences":made})
    return np.asarray(X,np.float32),np.asarray(Y,np.int64),layout_rows

class GoalGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(75,96),nn.ReLU(),nn.Linear(96,64),nn.ReLU())
        self.gru=nn.GRU(64,CFG["gru_hidden"],batch_first=True)
        self.head=nn.Linear(CFG["gru_hidden"],len(BIN))
    def forward(self,x,hidden=None):
        z,h=self.gru(self.encoder(x),hidden)
        return self.head(z),h

def save_weights(model,path):
    np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
def load_weights(path):
    model=GoalGRU()
    expected=model.state_dict()
    with np.load(path,allow_pickle=False) as d:
        if set(d.files)!=set(expected):raise ValueError("unexpected checkpoint keys")
        state={}
        for k,v in expected.items():
            a=d[k]
            if a.shape!=tuple(v.shape) or a.dtype!=v.numpy().dtype or not np.isfinite(a).all():
                raise ValueError(f"invalid checkpoint array: {k}")
            state[k]=torch.from_numpy(a.copy())
        model.load_state_dict(state,strict=True)
    return model.eval()

def angular_metrics(model,x,y):
    with torch.no_grad():
        logits=torch.cat([model(torch.from_numpy(v))[0] for v in np.array_split(x,max(1,len(x)//128))])
        y=torch.from_numpy(y);pred=logits.argmax(-1);diff=(pred-y).abs();diff=torch.minimum(diff,len(BIN)-diff)
        return {"cross_entropy":float(nn.functional.cross_entropy(logits.reshape(-1,len(BIN)),y.flatten())),"heading_mae_deg":float(diff.float().mean()*360/len(BIN)),"within_30deg":float((diff<=2).float().mean())}

def train(output):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(CFG["seed"]);rng=np.random.default_rng(CFG["seed"])
    tr0,tr1=CFG["train_layout_seeds"];va0,va1=CFG["validation_layout_seeds"]
    x,y,rows=generate_layouts(range(tr0,tr1+1),CFG["sequences_per_layout"])
    xv,yv,valrows=generate_layouts(range(va0,va1+1),CFG["sequences_per_layout"])
    assert len(x)>0 and len(xv)>0
    print("train",x.shape,"validation",xv.shape,flush=True)
    model=GoalGRU();opt=torch.optim.AdamW(model.parameters(),lr=CFG["learning_rate"])
    hist=[];best=float("inf")
    tx=torch.from_numpy(x);ty=torch.from_numpy(y)
    for i in range(CFG["updates"]):
        ix=rng.integers(len(x),size=CFG["batch_sequences"])
        l,_=model(tx[ix])
        # Neighbour bins reflect angular metric; preserve multimodal teacher labels.
        target=ty[ix];ce=nn.functional.cross_entropy(l.reshape(-1,len(BIN)),target.flatten())
        opt.zero_grad();ce.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if i%100==0 or i+1==CFG["updates"]:
            row={"update":i+1,"train_loss":float(ce.detach()),"validation":angular_metrics(model,xv,yv)}
            hist.append(row);print(json.dumps(row),flush=True)
            if row["validation"]["cross_entropy"]<best:
                best=row["validation"]["cross_entropy"];save_weights(model,output/"nav_v01.npz")
    report={"scope":"new procedural analytical range/teacher sequences; not native physics samples; disjoint generated layouts; no closed-loop result here",
            "train_layouts":rows,"validation_layouts":valrows,"train_sequences":len(x),"validation_sequences":len(xv),"train_samples":int(y.size),"validation_samples":int(yv.size),"history":hist,"best_cross_entropy":best,"seed":CFG["seed"]}
    (output/"train_report.json").write_text(json.dumps(report,indent=2)+"\n")

def command(theta,distance):
    # Learned heading -> bounded body-frame command; no global path in runtime.
    v=min(.55,1.15*distance)
    return np.array([v*max(.1,math.cos(theta)),np.clip(.45*math.sin(theta),-.22,.22),np.clip(1.6*theta,-.8,.8)])

def guarded_heading(logits,scan):
    """Conservative development mask based only on observed range hit points."""
    angles=ANG
    hits=np.stack([np.cos(angles)*scan+CFG["sensor_origin_forward_m"],np.sin(angles)*scan],axis=1)[scan<3.99]
    scores=np.asarray(logits).copy()
    if len(hits):
        for j,theta in enumerate(BIN):
            u=np.array([math.cos(theta),math.sin(theta)])
            ahead=hits@u
            # Mask motion toward points inside a swept-footprint neighbourhood.
            nearby=np.linalg.norm(hits-.27*u,axis=1)<.43
            if np.any(nearby&(ahead>.08)):scores[j]=-np.inf
    if not np.isfinite(scores).any():
        j=int(np.argmax(logits));return float(BIN[j]),False
    j=int(np.argmax(scores))
    return float(BIN[j]),True

class ReactiveGuidance:
    """Hybrid local navigation: GRU selects a detour side; ray safety and hysteresis execute it.

    No global map, pose oracle or scene ID. The heuristic comparator uses
    exactly the same steering with a clearance-based rather than learned side.
    """
    def __init__(self):
        self.side=0;self.clear_ticks=0;self.decisions=0
    @staticmethod
    def points(scan):
        return np.stack([np.cos(ANG)*scan+CFG["sensor_origin_forward_m"],np.sin(ANG)*scan],axis=1)[scan<3.99]
    @staticmethod
    def clearance(theta,hits):
        if not len(hits):return 4.
        u=np.array([math.cos(theta),math.sin(theta)]);along=hits@u
        side=np.abs(hits@np.array([-u[1],u[0]]))
        relevant=(along>.02)&(side<.43)
        return float(np.min(along[relevant])) if np.any(relevant) else 4.
    def step(self,goal_angle,distance,scan,logits=None):
        hits=self.points(scan)
        clearance=self.clearance(goal_angle,hits)
        blocked=clearance < min(distance+.22,2.5)
        if blocked:
            self.clear_ticks=0
            if not self.side:
                rel=wrap(BIN-goal_angle)
                candidates=[(i,theta) for i,theta in enumerate(BIN) if .25<abs(rel[i])<1.8]
                if logits is not None:
                    # Learned heading distribution nominates a side; geometric clearance
                    # resolves ties for physically blocked candidates.
                    rank=lambda q:float(logits[q[0]])+.5*min(self.clearance(q[1],hits),2.)
                else:
                    rank=lambda q:min(self.clearance(q[1],hits),2.)-.2*abs(rel[q[0]])
                j,best=max(candidates,key=rank)
                self.side=1 if rel[j]>0 else -1;self.decisions+=1
        elif self.side:
            self.clear_ticks+=1
            if self.clear_ticks>=5:
                self.side=0;self.clear_ticks=0
        if not self.side:
            return goal_angle, True
        # A consistent detour side avoids oscillation under symmetric obstacles.
        # At closer range prefer a tangential movement, at longer range a diagonal.
        preferred=math.radians(72 if clearance<.9 else 50 if blocked else 28)
        rel=wrap(BIN-goal_angle)
        cand=[]
        for i,theta in enumerate(BIN):
            relside=self.side*rel[i]
            if not .20<relside<2.2:continue
            c=self.clearance(theta,hits)
            if c<.57:continue
            rank=-abs(relside-preferred)+.20*min(c,2.)
            if logits is not None:rank+=.08*float(logits[i]-np.max(logits))
            cand.append((rank,float(theta)))
        if not cand:
            return float(wrap(goal_angle+self.side*1.45)),False
        return max(cand)[1], True

def model_for(cache,name,boxes):
    if name in SPEC["scenes"]:
        xml=scene_xml(name)
    else:
        from benchmark.physics_benchmark import scene_xml as original
        # Start with public open scene and insert only the original procedural obstacle geoms.
        xml=original("open")
        geoms="\n".join(f'<geom name="obstacle_{i}" type="box" pos="{x} {y} {hz}" size="{hx} {hy} {hz}" rgba=".42 .48 .55 1" friction=".9 .01 .001"/>' for i,(x,y,hx,hy,hz) in enumerate(boxes))
        xml=xml.replace("</worldbody>",geoms+"</worldbody>")
    p=cache/"go2"/f"nav_v01_{name}.xml";p.write_text(xml)
    return mujoco.MjModel.from_xml_path(str(p))

def raycast(m,d,base,angles=None):
    R=d.xmat[base].reshape(3,3);yaw=math.atan2(R[1,0],R[0,0])
    origin=d.qpos[:3]+R@np.array([CFG["sensor_origin_forward_m"],0.,.02]);gid=np.array([-1],np.int32)
    groups=np.array([1,0,0,0,0,0],np.uint8);angles=ANG if angles is None else np.asarray(angles);scan=np.full(len(angles),4.)
    for j,a in enumerate(angles+yaw):
        dist=mujoco.mj_ray(m,d,origin,np.array([math.cos(a),math.sin(a),0.]),groups,True,base,gid)
        if dist>=0:scan[j]=min(dist,4.)
    return scan

def rollout(m,ppo,net,name,seed,method,video=None,dagger_observer=None,teacher_probability=.85,continuous_model=None,command_observer=None,range_noise_m=0.,range_dropout=0.,goal_override=None,start_offset_m=.07,initial_yaw_range=.1,timeout_s=None,terrain_policy=None,terrain_command_adapter=None,start_xy=None,start_yaw=None,range_command_guard=None,navigation_override=None,physics_receipt=None,range_observer=None,auxiliary_scan_observer=None,pose_audit_observer=None,dynamics_audit_observer=None,camera_audit_observer=None):
    native_steps=0;numeric_valid=True
    rng=np.random.default_rng(seed);d=mujoco.MjData(m)
    if auxiliary_scan_observer is not None:
        aux_rng=np.random.default_rng(seed+79191);aux_mask=np.arange(360)%5!=0;aux_angles=(np.arange(360)*2*np.pi/360)[aux_mask]
    p0=np.array([0.,0.] if start_xy is None else start_xy,dtype=float)+rng.uniform(-start_offset_m,start_offset_m,2)
    yaw0=float((0. if start_yaw is None else start_yaw)+rng.uniform(-initial_yaw_range,initial_yaw_range))
    d.qpos[:3]=[*p0,.34];d.qpos[3:7]=[math.cos(yaw0/2),0,0,math.sin(yaw0/2)]
    ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in NAMES];qa=m.jnt_qposadr[ids];va=m.jnt_dofadr[ids]
    aids=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,n.removesuffix("_joint")) for n in NAMES]);d.qpos[qa]=DEFAULT;mujoco.mj_forward(m,d)
    base=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"base");goal=np.array([3.6,0.] if goal_override is None else goal_override,dtype=float)
    obs_ids={i for i in range(m.ngeom) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or "").startswith("obstacle_")}
    odom_pos=p0.copy();odom_yaw=yaw0;last=np.zeros(12);hidden=None;cmd=np.zeros(3);status="TIMEOUT";contact=False;travel=0.;old=d.qpos[:2].copy();n_masks=0
    guidance=ReactiveGuidance();teacher=ReactiveGuidance();prev_command=np.zeros(3,dtype=np.float32)
    if terrain_policy is not None:
        from types import SimpleNamespace
        from training_public.rough_reference_v04 import permutation,height_scan,C as rough_cfg
        perm=permutation("type_FLFRRLRR");ray_env=SimpleNamespace(model=m,data=d,base=base)
    renderer=writer=None
    if video:
        import subprocess
        renderer=mujoco.Renderer(m,width=960,height=540)
        writer=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","960x540","-framerate","25","-i","-","-c:v","libx264","-pix_fmt","yuv420p",str(video)],stdin=subprocess.PIPE)
    try:
        for t in range(int((CFG["elapsed_limit_s"] if timeout_s is None else timeout_s)/.02)):
            p=d.qpos[:2].copy();R=d.xmat[base].reshape(3,3)
            if dynamics_audit_observer is not None:
                dynamics_audit_observer(t,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy())
            travel+=float(np.linalg.norm(p-old));old=p
            if t>15 and (d.qpos[2]<.19 or R[2,2]<.55):status="FALL";break
            if contact:status="OBSTACLE_CONTACT";break
            if np.linalg.norm(goal-p)<CFG["goal_tolerance_m"] and t>25:status="REACHED";break
            if not(BOUNDS[0]<p[0]<BOUNDS[1] and BOUNDS[2]<p[1]<BOUNDS[3]):status="OUT_OF_BOUNDS";break
            # Free-joint qvel is world translational velocity and local angular velocity.
            # Transform the velocity sensor into the base frame, not the inertial frame.
            vel=np.r_[d.qvel[3:6],R.T@d.qvel[:3]]
            if t%5==0:
                if pose_audit_observer is not None:
                    # Diagnostic copy only; no physical pose to control callbacks.
                    pose_audit_observer(t//5,p.copy(),float(math.atan2(R[1,0],R[0,0])))
                scan=raycast(m,d,base)
                if range_observer is not None:clean_scan=scan.copy();drop_mask=np.zeros(72,dtype=bool)
                if range_noise_m or range_dropout:
                    scan=np.clip(scan+rng.normal(0.,range_noise_m,72),.01,4.)
                    drop_mask=rng.random(72)<range_dropout
                    scan[drop_mask]=4.
                if range_observer is not None:
                    # Offline receipt only; independent copies, never passed to policy.
                    range_observer(clean_scan,scan.copy(),drop_mask.copy(),odom_pos.copy(),float(odom_yaw))
                if camera_audit_observer is not None and t%25==0:
                    # Research-only observer: no return value used by navigation.
                    camera_audit_observer(t//5,d,odom_pos.copy(),float(odom_yaw))
                if auxiliary_scan_observer is not None and t%50==0:
                    # Extra measured rays for localization only. Original 72 noisy values and RNG stay unchanged.
                    extra=raycast(m,d,base,aux_angles)
                    if range_noise_m or range_dropout:
                        extra=np.clip(extra+aux_rng.normal(0.,range_noise_m,len(extra)),.01,4.)
                        extra[aux_rng.random(len(extra))<range_dropout]=4.
                    dense=np.empty(360);dense[::5]=scan;dense[aux_mask]=extra
                    auxiliary_scan_observer(t//5,dense.copy())
                distance=float(np.linalg.norm(goal-odom_pos))
                goal_angle=wrap(math.atan2(*(goal-odom_pos)[::-1])-odom_yaw)
                if method in ("continuous_teacher","continuous_raw","continuous_mix"):
                    feat=local_features(scan,odom_pos,odom_yaw,goal)
                    if method != "continuous_raw":
                        theta,allowed=teacher.step(goal_angle,distance,scan)
                        target_cmd=command(theta,distance)
                        if not allowed:target_cmd[:2]=0.
                        if distance<.24:target_cmd[:]=0.
                        if command_observer is not None:command_observer(feat.copy(),prev_command.copy(),target_cmd.copy(),teacher.side)
                    if continuous_model is not None:
                        with torch.no_grad():pred,hidden=continuous_model.infer(feat,prev_command,hidden)
                    if method=="continuous_teacher" or (method=="continuous_mix" and rng.random()<teacher_probability):
                        cmd=target_cmd
                    else:cmd=pred
                    # Learned policy directly proposes body commands, no rule-based steering/masking.
                    # Same goal stop radius as v0.1; bounded actuator command contract.
                    if distance<.24:cmd[:]=0.
                    prev_command=cmd.copy().astype(np.float32)
                elif method=="direct":
                    angle=goal_angle;allowed=True
                elif method=="heuristic":
                    angle,allowed=guidance.step(goal_angle,distance,scan)
                else:
                    feat=local_features(scan,odom_pos,odom_yaw,goal)
                    with torch.no_grad():logits,hidden=net(torch.from_numpy(feat)[None,None],hidden)
                    scores=logits[0,0].numpy()
                    if method=="dagger_mix":
                        teacher_angle,teacher_allowed=teacher.step(goal_angle,distance,scan)
                        if dagger_observer is not None:
                            label=int(np.round((wrap(teacher_angle)+np.pi)/(2*np.pi)*len(BIN)))%len(BIN)
                            dagger_observer(feat.copy(),label)
                        if rng.random()<teacher_probability or not teacher_allowed:
                            angle,allowed=teacher_angle,teacher_allowed
                        else:angle,allowed=float(BIN[int(np.argmax(scores))]),True
                    elif method=="learned_hybrid":angle,allowed=guidance.step(goal_angle,distance,scan,scores)
                    elif method=="learned_guard":angle,allowed=guarded_heading(scores,scan)
                    else:angle,allowed=float(BIN[int(np.argmax(scores))]),True
                if method not in ("continuous_teacher","continuous_raw","continuous_mix"):
                    cmd=command(angle,distance)
                    if not allowed:cmd[:2]=0.;n_masks+=1
                    if distance<.24:cmd[:]=0.
                if range_command_guard is not None:
                    cmd,intervened=range_command_guard(scan,cmd,goal_angle,distance,vel)
                    n_masks+=int(intervened)
                if navigation_override is not None:
                    replacement=np.asarray(navigation_override(scan.copy(),odom_pos.copy(),float(odom_yaw),goal.copy(),cmd.copy()),dtype=float)
                    if replacement.shape!=(3,) or not np.isfinite(replacement).all():
                        raise ValueError("invalid navigation override")
                    cmd=replacement
            applied=cmd*min(1.,t/25)
            if terrain_command_adapter is not None:
                if terrain_policy is None:raise ValueError('adapter requires terrain policy')
                applied=terrain_command_adapter(applied,vel)
            if terrain_policy is None:
                obs=np.r_[vel[:3]*.2,R.T@np.array([0.,0.,-1.]),applied,d.qpos[qa]-DEFAULT,d.qvel[va]*.05,last].astype(np.float32)
                last=ppo.run(None,{ppo.get_inputs()[0].name:obs[None]})[0].reshape(-1).astype(float)
                target=DEFAULT+.25*np.clip(last,-100,100)
            else:
                # 235D source contract: the same high-level body-frame command,
                # measured downward height scan, source joint order and history.
                obs=np.r_[vel[3:6],vel[:3],R.T@np.array([0.,0.,-1.]),applied,
                          (d.qpos[qa]-DEFAULT)[perm],d.qvel[va][perm],last,height_scan(ray_env)].astype(np.float32)
                last=terrain_policy.run(None,{terrain_policy.get_inputs()[0].name:obs[None]})[0].reshape(-1).astype(float)
                mapped=np.zeros(12);mapped[perm]=last
                target=DEFAULT+rough_cfg["action_scale_rad"]*mapped
            for k in range(DECIMATION):
                v=d.qvel[va];u=25*(target-d.qpos[qa])-.5*v
                if terrain_policy is not None:
                    effort=rough_cfg["actuator_effort_limit_Nm"];limit=rough_cfg["actuator_velocity_limit_rad_s"]
                    u=np.clip(u,np.clip(-effort*(1+v/limit),-effort,0.),np.clip(effort*(1-v/limit),0.,effort))
                d.ctrl[aids]=np.clip(u,m.actuator_ctrlrange[aids,0],m.actuator_ctrlrange[aids,1]);mujoco.mj_step(m,d);native_steps+=1
                if physics_receipt is not None:numeric_valid &= bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
                if any(c.geom1 in obs_ids or c.geom2 in obs_ids for c in d.contact[:d.ncon]):contact=True
            # integrate simulated body velocity and yaw gyroscope, not qpos XY
            c,s=math.cos(odom_yaw),math.sin(odom_yaw)
            odom_pos+=.02*np.array([c*vel[3]-s*vel[4],s*vel[3]+c*vel[4]])
            odom_yaw=wrap(odom_yaw+.02*float(vel[:3]@R.T@np.array([0.,0.,1.])))
            if renderer is not None and t%2==0:
                camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE;camera.lookat[:]=[1.8,0,.1];camera.distance=5.7;camera.azimuth=135;camera.elevation=-27
                renderer.update_scene(d,camera=camera);writer.stdin.write(renderer.render().tobytes())
    finally:
        if renderer is not None:renderer.close()
        if writer is not None:writer.stdin.close();assert writer.wait()==0
    if physics_receipt is not None:
        physics_receipt.update(native_steps=native_steps,numeric_valid=numeric_valid,warnings=[int(w.number) for w in d.warning],dt_s=float(m.opt.timestep))
    return {"layout":name,"seed":seed,"method":method,"status":status,"success":status=="REACHED","duration_s":round(float(d.time),3),"goal_error_m":round(float(np.linalg.norm(goal-d.qpos[:2])),3),"travel_m":round(travel,3),"odometry_xy_error_m":round(float(np.linalg.norm(odom_pos-d.qpos[:2])),3),"guard_halt_decisions":n_masks,"detour_side_decisions":int(guidance.decisions),"obstacle_contact":contact}

def evaluate(output,weights,cache,scenes,seeds,methods,video):
    cache=ensure_assets(cache);net=load_weights(weights);torch.set_num_threads(1);ppo=policy_session(cache);rows=[]
    for name in scenes:
        boxes=np.asarray(SPEC["scenes"][name]["obstacles"],float).reshape(-1,5) if name in SPEC["scenes"] else layout(int(name.removeprefix("holdout_")))
        m=model_for(cache,name,boxes)
        for method in methods:
            for seed in seeds:
                r=rollout(m,ppo,net,name,seed,method,video);rows.append(r);print(json.dumps(r),flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({"scope":"native MuJoCo; learned goal-conditioned high-level GRU; no map at runtime; simulated ray sensor and integrated body velocity/IMU odometry; third-party frozen PPO locomotion; ground truth evaluator only","trials":rows},indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    tr=sub.add_parser("train");tr.add_argument("--output",type=Path,required=True)
    ev=sub.add_parser("evaluate");ev.add_argument("--weights",type=Path,required=True);ev.add_argument("--output",type=Path,required=True);ev.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    ev.add_argument("--scenes",nargs="+",default=["open","detour","slalom"]+[f"holdout_{i}" for i in CFG["test_layout_seeds"]]);ev.add_argument("--seeds",nargs="+",type=int,default=CFG["test_robot_seeds"]);ev.add_argument("--methods",nargs="+",default=["direct","learned_raw","learned_hybrid","heuristic"],choices=["direct","learned_raw","learned_guard","learned_hybrid","heuristic"]);ev.add_argument("--video",type=Path)
    a=p.parse_args()
    if a.mode=="train":train(a.output)
    else:
        if a.video and len(a.scenes)*len(a.seeds)*len(a.methods)!=1:p.error("video requires one trial")
        evaluate(a.output,a.weights,a.cache,a.scenes,a.seeds,a.methods,a.video)
