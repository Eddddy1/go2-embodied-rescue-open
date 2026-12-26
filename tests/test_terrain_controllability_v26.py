# SPDX-License-Identifier: Apache-2.0
import io,hashlib,json,lzma,unittest,zipfile
import numpy as np
from benchmark.fetch_assets import ROOT
from replay_contract import assert_native_replay
from training_public import terrain_controllability_v26 as m
from training_public.terrain_controllability_pack_v26 import read_pair
class ControllabilityTests(unittest.TestCase):
    def test_budget_coverage_and_numeric(self):
        sets=[set(x) for x in m.C["train"]]+[set(m.C[k]) for k in ("validation","test")]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
        root=ROOT/"evidence/controllability_v26";labels=0
        for arm in m.ARMS:
            r=json.loads(lzma.decompress((root/f"{arm}_training.json.xz").read_bytes()))
            self.assertEqual(len(r["manifest"]),80)
            for q in r["rounds"]:
                self.assertEqual(q["attempts"],40);self.assertEqual(q["updates"],800)
                if arm=="controllable":
                    self.assertEqual(q["selection_reasons"]["uniform_reserved"],8)
                    for cat,n in q["candidate_categories"].items():self.assertGreaterEqual(q["selected_categories"].get(cat,0),min(n,2))
                for x in q["branches"]:
                    self.assertEqual(x["accepted"],x["useful"])
                    if x["accepted"]:self.assertTrue(x["safe"] and x["pre_guard"])
            actor=m.load_actor(ROOT/f"models/terrain_controllability_{arm}_v26.npz");self.assertEqual(actor(np.zeros(256,np.float32)).shape,(12,))
    def test_all_paired_archives(self):
        root=ROOT/"evidence/controllability_v26/pairs";index=json.loads((root/"index.json").read_text());n=0;pairs=0
        for q in index["shards"]:
            p=root/q["file"];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),q["sha256"]);self.assertLess(p.stat().st_size,900000)
            with zipfile.ZipFile(p) as z:
                for member in q["members"]:
                    raw=z.read(member["file"]);self.assertEqual(hashlib.sha256(raw).hexdigest(),member["sha256"])
                    with np.load(io.BytesIO(raw),allow_pickle=False) as a:
                        self.assertEqual(len(a["teacher"]),member["rows"])
                        if member["rows"]:
                            self.assertEqual(a["action"].shape[1],12);self.assertTrue(np.isfinite(a["integration"]).all())
                            for k in (0,1):
                                idx=np.flatnonzero(a["teacher"]==k)
                                if len(idx)>1:np.testing.assert_array_equal(a["integration"][idx[1:]],a["next_integration"][idx[:-1]])
                    n+=member["rows"];pairs+=1
        self.assertEqual(n,index["rows"]);self.assertEqual(pairs,index["pairs"])
    def test_native_actual_pair_replay(self):
        cache=ROOT/".asset_cache";ref=cache/"rough_reference_v04"
        if not (cache/"go2/go2.xml").exists() or not ref.exists():self.skipTest("fetch pinned assets")
        root=ROOT/"evidence/controllability_v26";r=json.loads(lzma.decompress((root/"controllable_training.json.xz").read_bytes()))
        br=next(x for x in r["rounds"][0]["branches"] if x["accepted"])
        member=next(x for x in r["manifest"] if x["round"]==0 and x["id"]==br["id"])
        snap=m.from_json(member["snapshot"]);actor=m.load_actor(ROOT/"models/terrain_direct_distill_v20.npz");e=m.v.new_probe(cache,m.fetch_reference(ref))
        with np.load(io.BytesIO(read_pair(root/"pairs",member["file"])),allow_pickle=False) as z:
            np.testing.assert_array_equal(z["integration"][0],snap["integration"])
        for teacher,key in ((False,"learner"),(True,"teacher")):
            a,_=m.future(e,snap,actor,teacher);repeat,_=m.future(e,snap,actor,teacher)
            assert_native_replay(self,a,repeat,br[key],discrete=("status","controls","native_substeps","step_pairs"),numeric={"progress_m":.001,"start_upright":.001,"final_upright":.001,"min_upright":.001,"edge_m":.001,"nonfoot_N":1.,"max_normal_N":1.})
if __name__=="__main__":unittest.main()
