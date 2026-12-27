# SPDX-License-Identifier: Apache-2.0
"""Forecast-detected strip exit transfers, independent of absolute stage."""
import numpy as np
from training_public.terrain_ssqp_strip_v127 import StripPlan,swing_ref,X1,H,EROSION,END
from training_public.terrain_ssqp_startup_v121 import START_STAGE
from training_public.terrain_leg_clearance_v130 import RESERVE

def sphere_box_signed(center,box_center,half,radius,rotation=None):
    """Exact signed distance for sphere vs oriented box, not a fit or threshold change."""
    local=np.asarray(center)-np.asarray(box_center)
    if rotation is not None:local=local@np.asarray(rotation)
    q=np.abs(local)-np.asarray(half)
    return np.linalg.norm(np.maximum(q,0.),axis=-1)+np.minimum(np.max(q,axis=-1),0.)-radius

def continuous_swing_phase(k,release,touchdown):
    """Phase of uninterrupted swing, with existing physical touch deadline."""
    if touchdown<=release:raise ValueError("touchdown must follow release")
    return float(np.clip((k-release)/(touchdown-release),0.,1.))

def sweep_only_extension_phase(k,release,original_touchdown,extension=2.):
    """Keep the original .2/.2 lift/drop durations, lengthen sweep only."""
    short=original_touchdown-release
    if short<=0 or extension<0:raise ValueError("invalid swing duration")
    t=float(np.clip(k-release,0.,short+extension))
    rise=.2*short;drop=.2*short;end=short+extension
    if t<rise:return .2*t/rise
    if t>end-drop:return .8+.2*(t-(end-drop))/drop
    return .2+.6*(t-rise)/(end-rise-drop)

def far_edge_exit(src,dst,height,edge,erosion):
    return bool(src[2]>height/2 and dst[2]<height/2 and dst[0]>=edge+erosion)

class EventTransferPlan(StripPlan):
    def __init__(self,g,d,feet,arm,exit_x,mode):
        super().__init__(g,d,feet,arm,exit_x)
        self.mode=mode;self.event_map={};self.receipts=[];self.rejected=False
        self.current_stage=0
        original=g["foot_reference"]
        def foot(name,k):
            period=k//g["GAIT_PERIOD"];boundary=period*g["GAIT_PERIOD"]
            if boundary<=START_STAGE or boundary>=END:return original(name,k)
            ev=self.forecast(boundary)
            if not ev or not ev["crossing"]:return original(name,k)
            hold=g["foothold"];incoming=ev["incoming"]
            if name in incoming:
                prior=self.event_map.get(boundary-g["GAIT_PERIOD"])
                if self.mode.startswith(("continuous","sweep")) and k<boundary+3 and prior and prior["crossing"]:
                    # Source/destination latched before upstream updates
                    # landed at boundary. Complete prior compressed swing
                    # through existing intended touchdown boundary+3.
                    phase=sweep_only_extension_phase(k,prior["release"],boundary) if self.mode.startswith("sweep") else continuous_swing_phase(k,prior["release"],boundary+3)
                    return swing_ref(np.asarray(ev["sources"][name]),np.asarray(ev["targets"][name]),phase,g["step_height"]),True
                return hold(name,period-1),bool(k<boundary+3)
            if k<ev["release"]:return hold(name,period-2),False
            end=boundary+g["GAIT_PERIOD"]
            if self.mode.startswith(("continuous","sweep")):
                follow=self.forecast(end) if end<END else None
                if follow and follow["crossing"]:
                    if self.mode.startswith("sweep"):
                        return swing_ref(hold(name,period-2),hold(name,period),sweep_only_extension_phase(k,ev["release"],end),g["step_height"]),True
                    end+=3
            phase=continuous_swing_phase(k,ev["release"],end)
            return swing_ref(hold(name,period-2),hold(name,period),phase,g["step_height"]),True
        def exit_drop(name,k):
            p,swing=foot(name,k)
            delta=g.get("early_exit_drop",{}).get(name,0)
            if not delta or not swing or p[0]<X1+EROSION:return p,swing
            # Same horizontal trajectory, contact schedule and original
            # touchdown deadline. Advance only descent on consecutive
            # trailing-edge events (forecast-derived, not absolute stages).
            for b in (k//g["GAIT_PERIOD"]*g["GAIT_PERIOD"],(k//g["GAIT_PERIOD"]+1)*g["GAIT_PERIOD"]):
                if not b-2<=k<=b+2 or b>=END:continue
                ev=self.forecast(b)
                prior=self.event_map.get(b-g["GAIT_PERIOD"])
                if not ev or name not in ev["crossing"] or not prior or not prior["crossing"]:continue
                phase=sweep_only_extension_phase(k+delta,prior["release"],b)
                early=swing_ref(np.asarray(ev["sources"][name]),np.asarray(ev["targets"][name]),phase,g["step_height"])
                if early[2]<p[2]:
                    p=np.asarray(p,float).copy();p[2]=early[2]
            return p,swing
        g["foot_reference"]=exit_drop if g.get("early_exit_drop") else foot

    def forecast(self,boundary):
        g=self.g;period=boundary//g["GAIT_PERIOD"]
        # Before boundary, recompute from the current forecast. Once the
        # boundary arrives, use the previous forecast (landed targets are
        # overwritten by upstream at the period transition).
        if self.current_stage<boundary:
            incoming=list(g["SWING_PAIRS"][(period-1)%2])
            endpoints={n:(g["foothold"](n,period-3),g["foothold"](n,period-1)) for n in incoming}
            crossing=[n for n,(s,d) in endpoints.items() if far_edge_exit(s,d,H,X1,EROSION)]
            old=self.event_map.get(boundary)
            if old is not None and old["crossing"]==crossing:
                old["targets"]={n:d.tolist() for n,(s,d) in endpoints.items()}
                old["sources"]={n:s.tolist() for n,(s,d) in endpoints.items()}
                return old
            self.event_map[boundary]=dict(boundary=boundary,incoming=incoming,crossing=crossing,
                targets={n:d.tolist() for n,(s,d) in endpoints.items()},sources={n:s.tolist() for n,(s,d) in endpoints.items()},release=boundary+5,
                actual_release=None,streak=np.zeros(4,dtype=int),prefix_min={n:None for n in crossing},
                observed=False,edge_min={n:None for n in crossing},nonfoot_min={n:None for n in crossing},early_penetration={n:False for n in crossing},unresolved_early={n:False for n in crossing},side_loaded={n:False for n in crossing},cert_nf={n:None for n in crossing},cert_prefix={n:None for n in crossing},cert_count={n:0 for n in crossing},cert_invalid={n:False for n in crossing})
        return self.event_map.get(boundary)

    def observe_all(self,stage,step,ground,top,side,dist,foot_idx,foot_centers,exact_foot=None,resolutions=None,certificate_values=None):
        for boundary,ev in self.event_map.items():
            if not ev["crossing"] or not boundary-4<=stage<=boundary+9:continue
            for n in ev["incoming"]:
                j=self.g["foot_names"].index(n);ground_target=ev["targets"][n][2]<H/2
                load=ground[j] if ground_target else top[j]
                ev["streak"][j]=ev["streak"][j]+1 if load>1. else 0
            for n in ev["crossing"]:
                j=self.g["foot_names"].index(n)
                nf=float(np.min(np.delete(dist[j],foot_idx[j])))
                # Preserve the prior FL prefix rule whenever no actual top
                # support is present. Intended top contact is not a collision.
                # Positive tiny top force is recorded separately, not mislabelled
                # as a nonfoot collision. In far-ground portion measure foot.
                # Keep any risk after support is released in the archive.
                val=nf if top[j]>0. and foot_centers[j][0]<=X1+.022 else min(nf,float(dist[j,foot_idx[j]]))
                old=ev["prefix_min"][n];ev["prefix_min"][n]=val if old is None else min(old,val)
                old_nf=ev["nonfoot_min"][n];ev["nonfoot_min"][n]=nf if old_nf is None else min(old_nf,nf)
                if exact_foot is not None:
                    exact=float(exact_foot[j])
                    if foot_centers[j][0]>=X1-.022:
                        old_edge=ev["edge_min"][n];ev["edge_min"][n]=exact if old_edge is None else min(old_edge,exact)
                    elif top[j]<=0. and exact<0.:
                        ev["early_penetration"][n]=True
                        if not (resolutions or {}).get((boundary,n),False):ev["unresolved_early"][n]=True
                    if side[j]>1.:ev["side_loaded"][n]=True
                if certificate_values is not None:
                    c=certificate_values.get(n)
                    if c is None or exact_foot is None or not np.isfinite(c):ev["cert_invalid"][n]=True
                    else:
                        ev["cert_count"][n]+=1
                        old_c=ev["cert_nf"][n];ev["cert_nf"][n]=c if old_c is None else min(old_c,c)
                        prefix=c if top[j]>0. and foot_centers[j][0]<=X1+.022 else min(c,float(exact_foot[j]))
                        old_c=ev["cert_prefix"][n];ev["cert_prefix"][n]=prefix if old_c is None else min(old_c,prefix)
            ev["observed"]=True

    def update(self,stage):
        self.current_stage=stage
        for boundary,ev in self.event_map.items():
            if not ev["crossing"] or not boundary<=stage<=boundary+5 or ev["actual_release"] is not None:continue
            ix=[self.g["foot_names"].index(n) for n in ev["incoming"]]
            support=bool(all(ev["streak"][j]>=3 for j in ix))
            clearance=bool(ev["observed"] and all(x is not None and x>=RESERVE for x in ev["prefix_min"].values()))
            if self.mode in ("event_edge","continuous_edge","sweep_edge","event_resolved","sweep_resolved","sweep_certified_resolved"):
                # Keep the proved FL conservative prefix requirement.
                # Other legs: separate intended top lift from actual trailing
                # edge crossing; exact sphere-box signed distance, same 5mm.
                clearance=bool(ev["observed"] and all(
                    ev["nonfoot_min"][n] is not None and ev["nonfoot_min"][n]>=RESERVE
                    and ev["edge_min"][n] is not None and ev["edge_min"][n]>=RESERVE
                    and not (ev["unresolved_early"][n] if self.mode.endswith("_resolved") else ev["early_penetration"][n]) and not ev["side_loaded"][n]
                    and (not n.startswith("FL") or (ev["prefix_min"][n] is not None and ev["prefix_min"][n]>=RESERVE))
                    for n in ev["crossing"]))
            old_clearance=clearance
            # Exact number of actual 2ms samples from the beginning of the
            # observed window to the completed stage; missing proof is rejection.
            expected=12*(stage-(boundary-4))
            certified=bool(ev["observed"] and all(
                ev["cert_count"][n]==expected and not ev["cert_invalid"][n]
                and ev["cert_nf"][n] is not None and ev["cert_nf"][n]>=RESERVE
                and ev["edge_min"][n] is not None and ev["edge_min"][n]>=RESERVE
                and not ev["unresolved_early"][n] and not ev["side_loaded"][n]
                and (not n.startswith("FL") or (ev["cert_prefix"][n] is not None and ev["cert_prefix"][n]>=RESERVE))
                for n in ev["crossing"]))
            if self.mode=="sweep_certified_resolved":clearance=certified
            if stage>=boundary+4:
                if self.mode in ("event_confirmed","event_edge","continuous_edge","sweep_edge","event_resolved","sweep_resolved","sweep_certified_resolved") and support and clearance:
                    ev["release"]=stage;ev["actual_release"]=stage
                elif stage==boundary+5:
                    if self.mode in ("event_confirmed","event_edge","continuous_edge","sweep_edge","event_resolved","sweep_resolved","sweep_certified_resolved"):self.rejected=True
                    else:ev["actual_release"]=stage
            self.receipts.append(dict(stage=stage,boundary=boundary,crossing=ev["crossing"],incoming=ev["incoming"],
                support=support,streak=ev["streak"].tolist(),prefix_min=dict(ev["prefix_min"]),nonfoot_min=dict(ev["nonfoot_min"]),edge_exact_min=dict(ev["edge_min"]),early_penetration=dict(ev["early_penetration"]),unresolved_early=dict(ev["unresolved_early"]),side_loaded=dict(ev["side_loaded"]),clearance=clearance,
                scheduled_release=ev["release"],actual_release=ev["actual_release"],rejected=self.rejected,old_clearance=old_clearance,certified_clearance=certified,cert_nf=dict(ev["cert_nf"]),cert_prefix=dict(ev["cert_prefix"]),cert_count=dict(ev["cert_count"]),cert_invalid=dict(ev["cert_invalid"]),cert_expected=expected))
        super().update(stage)
