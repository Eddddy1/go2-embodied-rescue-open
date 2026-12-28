# SPDX-License-Identifier: Apache-2.0
"""Independent gate and archived native receipt checks for v178–180."""
import gzip,hashlib,json,math,unittest
from pathlib import Path
import numpy as np
from training_public.nav_arc_probe_v178 import LOCK,SEEDS,integrated_motion,summarize as probe_summary
from training_public.nav_arc_route_v179 import DEV,TEST,CONF,gate,summarize as route_summary
from training_public import nav_v01 as old
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"evidence/nav_arc_v178"

def read(path):
    return json.loads(gzip.open(path,"rt").read())

class ArcV180(unittest.TestCase):
    def test_integrated_rotation_wrap(self):
        # Synthetic arithmetic regression; not a physical trial.
        angles=np.linspace(3.0,3.4,11);p=np.zeros(2);samples=[]
        for i,a in enumerate(angles):
            if i:
                mid=(a+angles[i-1])/2
                p+=.02*np.array([math.cos(mid),math.sin(mid)])
            samples.append({"qpos":[*p,.3,math.cos(a/2),0.,0.,math.sin(a/2)]})
        q=integrated_motion(samples)
        self.assertAlmostEqual(q["yaw_rad"],.4)
        self.assertAlmostEqual(q["forward_m"],.2)
        self.assertAlmostEqual(q["absolute_lateral_m"],0.)
    def test_probe_archive(self):
        rows=read(DATA/"arc_probe_rows.json.gz")
        self.assertEqual(len(rows),16);self.assertEqual({r["seed"] for r in rows},set(SEEDS))
        self.assertEqual(json.loads((DATA/"protocol.json").read_text()),LOCK)
        for r in rows:
            self.assertTrue(r["physics"]["numeric_valid"]);self.assertEqual(r["physics"]["native_steps"],2250)
            self.assertEqual(len(r["samples"]),225);self.assertEqual(len(r["commands"]),45)
            self.assertTrue(np.isfinite([x["qpos"] for x in r["samples"]]).all())
            q=integrated_motion(r["samples"])
            for k in q:self.assertAlmostEqual(q[k],r["motion"][k],places=10)
        report=probe_summary(rows)
        self.assertEqual(report["qualified"],8);self.assertTrue(report["eligible"])
        self.assertEqual(report["actual_steps"],36000)
        archived=json.loads((DATA/"arc_probe_summary.json").read_text())
        for p,a in zip(report["paired"],archived["paired"]):
            for k,v in p.items():
                if isinstance(v,float):self.assertAlmostEqual(v,a[k],places=9)
                else:self.assertEqual(v,a[k])
    def test_lock(self):
        q=json.loads((DATA/"route_protocol_lock.json").read_text())
        self.assertEqual(q["config"],CONF);self.assertEqual(q["development"],list(DEV));self.assertEqual(q["test"],list(TEST))
        self.assertFalse(set(DEV)&set(TEST))
        self.assertEqual(q["source_sha256"],hashlib.sha256((ROOT/"training_public/nav_arc_route_v179.py").read_bytes()).hexdigest())
        self.assertEqual(q["flat_probe_sha256"],hashlib.sha256((DATA/"arc_probe_summary.json").read_bytes()).hexdigest())
    def test_empty_or_saturated_scan_not_admitted(self):
        pos=np.array([0.,0.]);yaw=0.;target=np.array([.7,.35]);goal=np.array([3.5,0.]);cmd=np.array([0.,0.,.8])
        b=np.zeros((1000,1000),bool)
        self.assertNotEqual(gate(b,np.full(72,4.),pos,yaw,target,goal,cmd,"turn")["decision"],"eligible")
        self.assertEqual(gate(b,np.ones(72),pos,yaw,target,goal,cmd,"align_turn")["decision"],"not_pure_turn")
    def test_development_archive_and_all_executed_guards(self):
        self.check_split("development",DEV)
    def test_independent_archive_and_all_executed_guards(self):
        self.check_split("test",TEST)
    def test_archive_only_episode_analysis(self):
        from training_public.nav_arc_analysis_v180 import measure
        archived=json.loads((DATA/"episode_analysis.json").read_text())
        for split in ("development","test"):
            q=measure(DATA,read(DATA/f"{split}_rows.json.gz"))
            r=archived[split]
            for k in ("n_episodes","complete_episodes","episode_ticks_histogram","retained_goal_count","u_reached_base","u_reached_arc","u_turn_ticks_base","u_turn_ticks_arc"):
                self.assertEqual(q[k],r[k])
            for k in ("fraction_complete_episode_forward_positive","median_body_forward_m_s","total_actual_body_forward_m","complete_active_time_s","retained_goal_duration_gain_median_s"):
                self.assertAlmostEqual(q[k],r[k],places=9)
    def check_split(self,split,seeds):
        rows=read(DATA/f"{split}_rows.json.gz")
        q=route_summary(rows,seeds,split);arch=json.loads((DATA/f"{split}_summary.json").read_text())
        for k in ("gained_goals","lost_goals","base_goals","arc_goals","new_unsafe","numeric_valid","attempts","native_steps","interventions","guard_violations","u_progress_gains","eligible"):
            self.assertEqual(q[k],arch[k])
        self.assertAlmostEqual(q["u_median_goal_gain_m"],arch["u_median_goal_gain_m"],places=9)
        for r in rows:
            file=DATA/r["root_archive"]
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(),r["root_sha256"])
            with np.load(file,allow_pickle=False) as z:
                a=z["root"];self.assertEqual(a.shape[1],14);self.assertTrue(np.isfinite(a).all());self.assertEqual(len(a),r["trace"]["counts"]["dynamics"])
            for e in r["arc_events"]:
                b=np.unpackbits(np.frombuffer(bytes.fromhex(e["blocked_hex"]),dtype=np.uint8))[:math.prod(e["shape"])].reshape(e["shape"]).astype(bool)
                g=gate(b,np.asarray(e["scan"]),np.asarray(e["estimated_xy"]),e["estimated_yaw"],np.asarray(e["target"]),np.asarray(e["goal"]),np.asarray(e["original_cmd"]),"turn")
                self.assertEqual(g["decision"],"eligible")
                self.assertEqual(e["executed_cmd"],[CONF["arc_vx_m_s"],e["original_cmd"][1],e["original_cmd"][2]])
                tick=e["tick"]
                self.assertEqual(r["rows"][tick]["cmd"],e["executed_cmd"]);self.assertTrue(r["rows"][tick]["arc_executed"])
                self.assertTrue(r["rows"][tick]["forward_grid"]);self.assertTrue(r["rows"][tick]["forward_live"])
if __name__=="__main__":unittest.main()
