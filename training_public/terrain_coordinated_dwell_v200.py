# SPDX-License-Identifier: Apache-2.0
"""Generic measured four-foot reserve scheduling, fixed global budget.
Known native simulator state/geometry only; not actual onboard estimation.
Two coordinated experiments: early reserve A and pre-heldout late-risk B.
"""
import numpy as np
import training_public.terrain_event_transfer_v140 as event
import training_public.terrain_ssqp_strip_v127 as strip
from training_public.terrain_leg_clearance_v130 import RESERVE
from training_public.terrain_support_scheduler_v199 import (LEGS,MAX_REALIZED_DWELLS,RESERVE_LEAD,
    reserve_grade,wait_grade,risk_grade,stable_on_plan)

class CoordinatedPlan(event.EventTransferPlan):
    policy="early_reserve"
    def __init__(self,*args,**kwargs):
        self.coordinated_events=[];self.coordinated_native=[];self.measurement_tail=[];self.realized_waits=0
        super().__init__(*args,**kwargs)
        if self.mode!="sweep_certified_resolved":raise ValueError("requires original certified mode")
    def previous(self,b):
        prior=[(k,x) for k,x in self.event_map.items() if k<b and x["crossing"]]
        return max(prior,key=lambda x:x[0])[1] if prior else None
    def reserve(self,b,ev,grade,previous):
        ev.update(coordinated_reserved=True,reserved_at=self.current_stage,wait_approved=False,dwell_stable=True,native_wait_rows=[],release=b+6)
        self.coordinated_events.append(dict(kind="reserve",policy=self.policy,stage=self.current_stage,boundary=b,crossing=ev["crossing"],
          incoming=ev["incoming"],previous_actual_release=None if previous is None else previous["actual_release"],scheduled_deadline=b+6,
          grade=grade,tail=self.measurement_tail[-3:],targets=ev["targets"],remaining=MAX_REALIZED_DWELLS-self.realized_waits))
    def forecast(self,b):
        ev=super().forecast(b)
        if not ev or not ev["crossing"]:return ev
        if self.policy=="early_reserve" and b-RESERVE_LEAD<=self.current_stage<b and ev["actual_release"] is None and not ev.get("coordinated_reserved"):
            prev=self.previous(b);ok=prev is None or (prev["actual_release"] is not None and prev["actual_release"]<=self.current_stage)
            grade=reserve_grade(self.measurement_tail,ev["incoming"],event.H,ok,MAX_REALIZED_DWELLS-self.realized_waits)
            if grade["admitted"]:self.reserve(b,ev,grade,prev)
        return ev
    def observe_all(self,stage,step,ground,top,side,dist,foot_idx,foot_centers,exact_foot=None,resolutions=None,certificate_values=None):
        super().observe_all(stage,step,ground,top,side,dist,foot_idx,foot_centers,exact_foot,resolutions,certificate_values)
        row=dict(stage=stage,step=step,ground=np.asarray(ground).tolist(),top=np.asarray(top).tolist(),side=np.asarray(side).tolist(),
          feet=np.asarray(foot_centers).tolist(),planes=[None if self.latest[n]["swing"] else self.latest[n]["plane"] for n in LEGS])
        self.measurement_tail=(self.measurement_tail+[row])[-3:]
        for b,ev in self.event_map.items():
            if ev.get("coordinated_reserved") and stage==b+5 and ev.get("wait_approved"):
                others=tuple(n for n in LEGS if n!=ev["missing"])
                stable=stable_on_plan(row,others,event.H)
                a=row|dict(boundary=b,missing=ev["missing"],stable_other=stable,incoming_streak=ev["streak"].tolist())
                self.coordinated_native.append(a);ev["native_wait_rows"].append(a);ev["dwell_stable"]&=stable
    @staticmethod
    def certify(ev,expected):
        return bool(ev["observed"] and all(
            ev["cert_count"][n]==expected and not ev["cert_invalid"][n]
            and ev["cert_nf"][n] is not None and ev["cert_nf"][n]>=RESERVE
            and ev["edge_min"][n] is not None and ev["edge_min"][n]>=RESERVE
            and not ev["unresolved_early"][n] and not ev["side_loaded"][n]
            and (not n.startswith("FL") or (ev["cert_prefix"][n] is not None and ev["cert_prefix"][n]>=RESERVE))
            for n in ev["crossing"]))
    def update(self,stage):
        self.current_stage=stage
        for boundary,ev in self.event_map.items():
            reserved=ev.get("coordinated_reserved",False);max_stage=boundary+(6 if reserved else 5)
            if not ev["crossing"] or not boundary<=stage<=max_stage or ev["actual_release"] is not None:continue
            ix=[self.g["foot_names"].index(n) for n in ev["incoming"]];support=bool(all(ev["streak"][j]>=3 for j in ix))
            old_clearance=bool(ev["observed"] and all(
                ev["nonfoot_min"][n] is not None and ev["nonfoot_min"][n]>=RESERVE
                and ev["edge_min"][n] is not None and ev["edge_min"][n]>=RESERVE
                and not ev["unresolved_early"][n] and not ev["side_loaded"][n]
                and (not n.startswith("FL") or (ev["prefix_min"][n] is not None and ev["prefix_min"][n]>=RESERVE))
                for n in ev["crossing"]))
            expected=12*(stage-(boundary-4));certified=self.certify(ev,expected);clearance=certified;grade=None;prediction=None
            # B: reserve at b+4 before original +5 transfer. Only if the
            # measured current trajectory risks missing old deadline, but
            # plausibly fits one additional stage. A prior proof is mandatory.
            if self.policy=="late_risk" and stage==boundary+4 and not reserved and not support:
                prev=self.previous(boundary);ok=prev is None or (prev["actual_release"] is not None and prev["actual_release"]<=stage)
                prediction=risk_grade(self.measurement_tail,ev["incoming"],ev["streak"],ev["targets"],clearance,
                    strip.X0,event.X1,event.H,event.EROSION,MAX_REALIZED_DWELLS-self.realized_waits)
                if ok and prediction["admitted"]:
                    self.reserve(boundary,ev,prediction,prev);reserved=True
            if stage>=boundary+4:
                dwell_ok=True
                if stage==boundary+6:dwell_ok=bool(ev.get("wait_approved") and ev["dwell_stable"] and len(ev["native_wait_rows"])==12)
                if support and clearance and dwell_ok:
                    ev["release"]=stage;ev["actual_release"]=stage
                    if reserved:self.coordinated_events.append(dict(kind="release",stage=stage,boundary=boundary,crossing=ev["crossing"],
                        used_dwell=stage==boundary+6,missing=ev.get("missing"),actual_streak=ev["streak"].tolist(),stable_dwell=dwell_ok,
                        remaining=MAX_REALIZED_DWELLS-self.realized_waits))
                elif stage==boundary+5:
                    if reserved:
                        grade=wait_grade(self.measurement_tail,ev["incoming"],ev["streak"],ev["targets"],clearance,
                            strip.X0,event.X1,event.H,event.EROSION,MAX_REALIZED_DWELLS-self.realized_waits)
                        if grade["admitted"] and not support:
                            ev["wait_approved"]=True;ev["missing"]=grade["missing"];self.realized_waits+=1
                            self.coordinated_events.append(dict(kind="wait",stage=stage,boundary=boundary,crossing=ev["crossing"],incoming=ev["incoming"],
                                grade=grade,targets=ev["targets"],tail=self.measurement_tail[-3:],
                                realized_waits=self.realized_waits,remaining=MAX_REALIZED_DWELLS-self.realized_waits))
                        else:self.rejected=True
                    else:self.rejected=True
                elif stage==boundary+6:self.rejected=True
            self.receipts.append(dict(stage=stage,boundary=boundary,crossing=ev["crossing"],incoming=ev["incoming"],
                support=support,streak=ev["streak"].tolist(),prefix_min=dict(ev["prefix_min"]),nonfoot_min=dict(ev["nonfoot_min"]),
                edge_exact_min=dict(ev["edge_min"]),early_penetration=dict(ev["early_penetration"]),unresolved_early=dict(ev["unresolved_early"]),
                side_loaded=dict(ev["side_loaded"]),clearance=clearance,scheduled_release=ev["release"],actual_release=ev["actual_release"],
                rejected=self.rejected,old_clearance=old_clearance,certified_clearance=certified,cert_nf=dict(ev["cert_nf"]),
                cert_prefix=dict(ev["cert_prefix"]),cert_count=dict(ev["cert_count"]),cert_invalid=dict(ev["cert_invalid"]),cert_expected=expected,
                coordinated_reserved=reserved,wait_approved=ev.get("wait_approved",False),grade=grade,risk_prediction=prediction,
                dwell_stable=ev.get("dwell_stable",True),remaining=MAX_REALIZED_DWELLS-self.realized_waits))
        event.StripPlan.update(self,stage)

class LateRiskPlan(CoordinatedPlan):
    policy="late_risk"
