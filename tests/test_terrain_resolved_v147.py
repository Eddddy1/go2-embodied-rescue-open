# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest
from pathlib import Path
from training_public.terrain_contact_resolve_v145 import separating_top_decision
from training_public.terrain_resolved_audit_v146 import audit
from training_public.terrain_higher_fixture_v147 import fixture,NINE
import training_public.terrain_ssqp_strip_v127 as strip
import training_public.terrain_event_transfer_v140 as event

P=Path(__file__).resolve().parents[1]/"evidence/terrain_resolved_v147"
class ResolvedContact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.q=audit(P)
    def test_actual_geometry_classifier_has_explicit_rejection(self):
        def c(x):return {"dist":x}
        pre={"center":[1.19,0.,.069],"exact":-.003,"vz":.2,"top":[c(-.003)]}
        post={"center":[1.19,0.,.070],"exact":-.002,"vz":.2,"top":[c(-.002)]}
        args=(True,True,1.23,.022,[1.,0.,.025],[.23,1.2,.025],0.)
        self.assertTrue(separating_top_decision(pre,post,[c(-.003)],*args)[0])
        for changed in (dict(post,top=[]),dict(post,exact=-.004,top=[c(-.004)]),dict(post,vz=0.),dict(post,center=[1.209,0.,.07])):
            self.assertFalse(separating_top_decision(pre,changed,[c(-.003)],*args)[0])
        self.assertFalse(separating_top_decision(pre,post,[],*args)[0])
        self.assertFalse(separating_top_decision(pre,post,[c(-.001)],*args)[0])
        self.assertFalse(separating_top_decision(pre,post,[c(-.003)],*args[:-1],2.)[0])
    def test_fresh_independent_joint_and_legacy_retained(self):
        self.assertEqual([self.q[s]["n"] for s in ("design","test")],[24,32])
        self.assertEqual([self.q[s]["steps"] for s in ("design","test")],[80220,106680])
        for s,q in self.q.items():
            self.assertEqual(q["numeric_valid"],q["n"])
            self.assertEqual(q["queries"],q["steps"]*20)
            for v,r in q["variants"].items():
                self.assertEqual(r["decisions"],r["accepted"])
                self.assertEqual(r["rejected"],0)
                self.assertEqual(r["extra_decisions"],0)
                self.assertEqual(r["old_full_joint"],0)
        t=self.q["test"]["variants"]
        self.assertEqual((t["event_edge"]["strict"],t["sweep_resolved"]["strict"]),(14,16))
        self.assertEqual((t["event_edge"]["resolved_joint"],t["sweep_resolved"]["resolved_joint"]),(14,16))
        self.assertEqual((t["sweep_resolved"]["literal_joint"],t["sweep_resolved"]["actual_confirmed"]),(0,64))
        self.assertEqual(t["sweep_resolved"]["decisions"],36)
    def test_archive_recomputed_summary(self):
        old=json.loads((P/"summary.json").read_text())
        for split,q in self.q.items():
            for k in ("n","steps","numeric_valid","queries","variants"):self.assertEqual(q[k],old[split][k])
    def test_higher_fixture_scope_and_restore(self):
        old=(strip.STRIP_SPEC,strip.STRIP_SCENE,strip.X0,strip.X1,strip.H,event.X1,event.H)
        with fixture(NINE):
            self.assertEqual(strip.STRIP_SPEC,NINE)
            self.assertAlmostEqual(strip.X0,.78)
            self.assertAlmostEqual(event.H,.09)
        self.assertEqual(old,(strip.STRIP_SPEC,strip.STRIP_SCENE,strip.X0,strip.X1,strip.H,event.X1,event.H))
        q=json.loads((P/"height_summary.json").read_text());self.assertEqual(len(q),8)
        self.assertEqual(sum(r["steps"] for r in q),15816)
        self.assertTrue(all(r["contract"]["strip"]==list(NINE) and r["status"]=="NONFOOT_CONTACT" and not r["qualified"] for r in q))
        self.assertTrue(all(r["stop_receipt"]["contacts"][0]["robot_body"]=="RL_calf" for r in q))
        self.assertEqual(sum(r["queries"] for r in q),316320)
    def test_higher_static_actual_snapshots(self):
        q=json.loads((P/"height_entry_ik.json").read_text());self.assertEqual(len(q),8)
        self.assertEqual(sum(len(r["samples"]) for r in q),128)
        self.assertEqual(sum(x["result"]["forward_calls"] for r in q for x in r["samples"]),527)
        self.assertEqual(sum(x["result"]["distance_queries"] for r in q for x in r["samples"]),1280)
        self.assertTrue(all(x["qualified"] for r in q for x in r["samples"]))
        self.assertTrue(all(r["actual_at_stop"][0]-r["expected_stance_x"]>.018 for r in q))
