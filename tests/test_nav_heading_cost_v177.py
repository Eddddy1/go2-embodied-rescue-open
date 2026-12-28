# SPDX-License-Identifier: Apache-2.0
"""Heading-aware planning contract plus archive/physical-receipt regression."""
import gzip,hashlib,heapq,json,math,unittest
from pathlib import Path
import numpy as np
from training_public import nav_memory_v64 as v64,nav_clearance_v70 as v70,nav_v01 as old
from training_public.nav_heading_cost_v176 import heading_path,path_cost,TURN_EQUIVALENT_M,angle_gap
from training_public.nav_frontier_report_v177 import analyze,read
ROOT=Path(__file__).resolve().parents[1]/"evidence/nav_frontier_v177"

class HeadingCostV177(unittest.TestCase):
    def test_default_hook_exact_old_planner(self):
        b=np.zeros((7,8),bool);b[1:6,3]=True;b[4,3]=False;c=np.ones(b.shape)
        t=v70.ClearanceTracker(True,True,True)
        for a,z in (((0,0),(6,7)),((3,0),(3,6)),((2,2),(2,4))):
            self.assertEqual(t.plan_path(b,c,a,z,.4),v64.pathfind(b,c,a,z))
    def test_heading_cost_matches_independent_dijkstra(self):
        # Independent direction-state Dijkstra with metric cost, no A* heuristic.
        b=np.zeros((5,6),bool);b[1:4,2]=True;b[3,2]=False
        cost=np.ones(b.shape);cost[2,4]=1.7;start=(2,0);goal=(2,5);yaw=1.1
        path,_=heading_path(b,cost,start,goal,yaw)
        self.assertTrue(path)
        dirs=[(dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx]
        root=(start[0],start[1],None);d={root:0.};q=[(0.,0,root)];serial=0;opt=None
        def good(y,x):return 0<=y<b.shape[0] and 0<=x<b.shape[1] and not b[y,x]
        while q:
            z,_,u=heapq.heappop(q)
            if z!=d[u]:continue
            y,x,k=u
            if (y,x)==goal:opt=z;break
            for j,(dy,dx) in enumerate(dirs):
                v=(y+dy,x+dx,j)
                if not good(v[0],v[1]) or (dy and dx and (not good(y,v[1]) or not good(v[0],x))):continue
                prev=yaw if k is None else math.atan2(*dirs[k]);head=math.atan2(dy,dx)
                nd=z+math.hypot(dy,dx)*old.RES*cost[v[:2]]+TURN_EQUIVALENT_M*angle_gap(head,prev)
                if nd<d.get(v,math.inf):d[v]=nd;serial+=1;heapq.heappush(q,(nd,serial,v))
        self.assertAlmostEqual(path_cost(path,cost,yaw)["estimated_objective_m"],opt,places=10)
        b[3,2]=True;b[:,2]=True
        self.assertFalse(heading_path(b,cost,start,goal,yaw)[0])
    def test_preflight_map_replay_is_exact_and_not_independent(self):
        q=json.loads((ROOT/"preflight_serialization/receipt.json").read_text())
        self.assertEqual(q["attempts"],12);self.assertEqual(q["native_steps"],206820)
        for p in (ROOT/"preflight_serialization").glob("map_*.npz"):
            with np.load(p,allow_pickle=False) as a,np.load(ROOT/p.name,allow_pickle=False) as b:
                for k in a.files:np.testing.assert_array_equal(a[k],b[k])
    def test_probe_and_lock(self):
        q=json.loads((ROOT/"reverse_probe_summary.json").read_text())
        self.assertEqual(q["-1"]["qualified"],0);self.assertEqual(q["1"]["qualified"],8)
        self.assertEqual(q["-1"]["numeric_valid"],8);self.assertEqual(q["1"]["numeric_valid"],8)
        self.assertLess(q["-1"]["progress_median_m"],q["1"]["progress_median_m"])
        lock=json.loads((ROOT/"planning_lock.json").read_text())
        path=ROOT.parents[1]/"training_public/nav_heading_cost_v176.py"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),lock["source_sha256"])
        self.assertAlmostEqual(TURN_EQUIVALENT_M,lock["forward_actual_m_s"]/lock["turn_actual_rad_s"],places=12)
    def test_primary_native_receipts_and_matched_gate(self):
        a=read(ROOT/"diagnostic_rows.json.gz");b=read(ROOT/"development_rows.json.gz");t=read(ROOT/"test_rows.json.gz")
        self.assertEqual((len(a),len(b),len(t)),(12,12,32))
        self.assertFalse({r["layout_seed"] for r in a}&{r["layout_seed"] for r in t})
        self.assertEqual(len({r["layout_seed"] for r in t}),16)
        for r in a+b+t:
            self.assertTrue(r["physics"]["numeric_valid"]);self.assertEqual(r["diagnosis"]["forward_guard_violations"],0)
            for p in r.get("heading_plans",[]):
                if p["candidate_cost"] and p["baseline_cost"]:
                    self.assertLessEqual(p["candidate_cost"]["estimated_objective_m"],p["baseline_cost"]["estimated_objective_m"]+1e-8)
        q=analyze(ROOT);oldq=json.loads((ROOT/"summary.json").read_text())
        for k in ("actual_attempts","native_steps","numeric_valid","test_pairs","test"):
            self.assertEqual(q[k],oldq[k])
