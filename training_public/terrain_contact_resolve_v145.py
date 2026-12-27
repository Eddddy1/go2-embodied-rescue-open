# SPDX-License-Identifier: Apache-2.0
"""Same-state inboard top-contact liftoff classifier.

A zero force contact is never counted as a supporting foot. This only
classifies a signed overlap which is already geometrically opening at
an intended top surface; unknown, approaching, and side contacts reject.
"""
import numpy as np
import mujoco as mj
from training_public.terrain_ssqp_common_v118 import packhash
from training_public.terrain_event_transfer_v140 import sphere_box_signed

def separating_top_decision(pre,post,actual,source_top,swing,edge,radius,strip_center,half,side_load):
    eps=1e-10
    # Inboard: complete sphere remains inside trailing edge, not in edge band.
    # Also do not accept over the near edge or lateral face.
    safe_patch=lambda c: c[0]>=strip_center[0]-half[0]+radius and c[0]<edge-radius and abs(c[1]-strip_center[1])<=half[1]-radius
    checks=dict(source_top=bool(source_top),swing=bool(swing),patch=bool(safe_patch(pre["center"]) and safe_patch(post["center"])),
       negative_post=bool(post["exact"]<0.),opening=bool(post["exact"]>pre["exact"]),ascending=bool(pre["vz"]>0. and post["vz"]>0.),
       no_side=bool(side_load<=1.),actual_top=bool(actual),pre_top=bool(pre["top"]),post_top=bool(post["top"]),
       actual_pre_match=bool(any(abs(c["dist"]-pre["exact"])<=eps for c in actual) and any(abs(c["dist"]-pre["exact"])<=eps for c in pre["top"])),
       post_match=bool(any(abs(c["dist"]-post["exact"])<=eps for c in post["top"])))
    return bool(all(checks.values())),checks

class ContactResolver:
    def __init__(self,m,strip,feet):
        self.m=m;self.strip=strip;self.feet=list(feet)
        self.clone=mj.MjData(m);self.state_size=mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION)
        self.rows=[];self.forward_calls=0;self.distance_calls=0
        self.center=m.geom_pos[strip].copy();self.half=m.geom_size[strip].copy();self.radius=.022
        assert m.geom_type[strip]==mj.mjtGeom.mjGEOM_BOX and all(m.geom_type[i]==mj.mjtGeom.mjGEOM_SPHERE for i in feet)
    def state(self,d):
        z=np.zeros(self.state_size);mj.mj_getState(self.m,d,z,mj.mjtState.mjSTATE_INTEGRATION);return z
    def before(self,d):
        self.pre_state=self.state(d)
    def contact_top(self,d,foot):
        a=[];f=np.zeros(6);top=self.center[2]+self.half[2]
        for i in range(d.ncon):
            c=d.contact[i]
            if set((int(c.geom1),int(c.geom2)))!=set((int(foot),int(self.strip))):continue
            if abs(c.frame[2])<=.8 or abs(c.pos[2]-top)>self.radius:continue
            mj.mj_contactForce(self.m,d,i,f)
            a.append(dict(geom1=int(c.geom1),geom2=int(c.geom2),dist=float(c.dist),pos=c.pos.tolist(),
                      normal=c.frame[:3].tolist(),force=f.tolist(),efc_address=int(c.efc_address)))
        return a
    def clone_state(self,z,legs):
        mj.mj_setState(self.m,self.clone,z,mj.mjtState.mjSTATE_INTEGRATION)
        assert packhash(self.state(self.clone))==packhash(z)
        mj.mj_forward(self.m,self.clone);self.forward_calls+=1
        d=self.clone;data={}
        for j in legs:
            foot=self.feet[j];center=d.geom_xpos[foot].copy();J=np.zeros((3,self.m.nv));mj.mj_jacGeom(self.m,d,J,None,foot)
            exact=float(sphere_box_signed(center,d.geom_xpos[self.strip],self.m.geom_size[self.strip],self.radius,d.geom_xmat[self.strip].reshape(3,3)))
            native=float(mj.mj_geomDistance(self.m,d,foot,self.strip,10.,np.zeros(6)));self.distance_calls+=1
            assert abs(exact-native)<=1e-10
            data[j]=dict(center=center.tolist(),exact=exact,native=native,vz=float((J@d.qvel)[2]),top=self.contact_top(d,foot))
        return data
    def classify(self,d,stage,step,plan,exact,top,side,feet):
        # Only candidates with the previous gate's negative-zero-load
        # predicate, within a real forecasted crossing's observed interval.
        # All actual/native queries and load histories remain independently
        # recorded by the parent capture.
        candidates=[]
        for b,ev in getattr(plan,"event_map",{}).items():
            if not ev["crossing"] or not b-4<=stage<=b+9:continue
            for n in ev["crossing"]:
                j=plan.g["foot_names"].index(n)
                if feet[j,0]<self.center[0]+self.half[0]-self.radius and top[j]<=0. and exact[j]<0.:
                    candidates.append((b,n,j,ev))
        if not candidates:return {}
        js=sorted({j for b,n,j,_ in candidates})
        actual={j:self.contact_top(d,self.feet[j]) for j in js}
        post_state=self.state(d);pre=self.clone_state(self.pre_state,js);post=self.clone_state(post_state,js)
        output={}
        for b,n,j,ev in candidates:
            assert abs(post[j]["exact"]-exact[j])<=1e-10
            accepted,checks=separating_top_decision(pre[j],post[j],actual[j],
                bool(ev["sources"][n][2]>(self.center[2]+self.half[2])/2),
                bool(plan.latest[n]["swing"]),self.center[0]+self.half[0],self.radius,self.center,self.half,float(side[j]))
            output[(b,n)]=accepted
            self.rows.append(dict(step=step,stage=stage,boundary=b,leg=n,accepted=accepted,checks=checks,
                pre_sha=packhash(self.pre_state),post_sha=packhash(post_state),
                pre_integration=self.pre_state.tolist(),post_integration=post_state.tolist(),pre=pre[j],post=post[j],actual=actual[j],
                actual_top_load=float(top[j]),side_load=float(side[j]),planned_source=ev["sources"][n],planned_swing=bool(plan.latest[n]["swing"])))
        return output
