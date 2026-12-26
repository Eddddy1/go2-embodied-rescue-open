# SPDX-License-Identifier: Apache-2.0
import io,hashlib,json,lzma,unittest,zipfile
import numpy as np
from benchmark.fetch_assets import ROOT
from replay_contract import assert_native_replay
from training_public import terrain_controllability_v26 as m
from training_public import terrain_controllability_init_v26b as ext
from training_public.terrain_controllability_pack_v26 import read_pair
class ControllabilityInitTests(unittest.TestCase):
    def test_disjoint_coverage_archive(self):
        a={s for r in m.C["train"] for s in r}|set(m.C["validation"])|set(m.C["test"])
        b={s for r in ext.C_B["train"] for s in r}|set(ext.C_B["validation"])|set(ext.C_B["test"])
        self.assertFalse(a&b)
        root=ROOT/"evidence/controllability_v26b"
        for arm in m.ARMS:
            r=json.loads(lzma.decompress((root/f"{arm}_training.json.xz").read_bytes()));self.assertEqual(len(r["manifest"]),40)
            q=r["rounds"][0];self.assertEqual(q["attempts"],40);self.assertEqual(q["updates"],800)
            if arm=="controllable":
                self.assertEqual(q["selection_reasons"]["uniform_reserved"],8)
                for cat,n in q["candidate_categories"].items():self.assertGreaterEqual(q["selected_categories"].get(cat,0),min(2,n))
            actor=m.load_actor(ROOT/f"models/terrain_controllability_init_{arm}_v26b.npz");self.assertEqual(actor(np.zeros(256,np.float32)).shape,(12,))
        index=json.loads((root/"pairs/index.json").read_text());n=0;pairs=0
        for q in index["shards"]:
            p=root/"pairs"/q["file"];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),q["sha256"]);self.assertLess(p.stat().st_size,900000)
            with zipfile.ZipFile(p) as z:
                for member in q["members"]:
                    raw=z.read(member["file"]);self.assertEqual(hashlib.sha256(raw).hexdigest(),member["sha256"])
                    with np.load(io.BytesIO(raw),allow_pickle=False) as a:
                        self.assertEqual(len(a["teacher"]),member["rows"])
                        if member["rows"]:
                            for k in (0,1):
                                ix=np.flatnonzero(a["teacher"]==k)
                                if len(ix)>1:np.testing.assert_array_equal(a["integration"][ix[1:]],a["next_integration"][ix[:-1]])
                    pairs+=1;n+=member["rows"]
        self.assertEqual(pairs,120);self.assertEqual(n,index["rows"])
    def test_native_historical_init_pair(self):
        cache=ROOT/".asset_cache";ref=cache/"rough_reference_v04"
        if not (cache/"go2/go2.xml").exists() or not ref.exists():self.skipTest("fetch pinned assets")
        root=ROOT/"evidence/controllability_v26b";r=json.loads(lzma.decompress((root/"controllable_training.json.xz").read_bytes()))
        b=next(x for x in r["rounds"][0]["branches"] if x["teacher"] is not None)
        p=next(q for q in r["manifest"] if q["id"]==b["id"])
        snap=m.from_json(p["snapshot"]);actor=m.load_actor(ext.INIT);e=m.v.new_probe(cache,m.fetch_reference(ref))
        with np.load(io.BytesIO(read_pair(root/"pairs",p["file"])),allow_pickle=False) as z:np.testing.assert_array_equal(z["integration"][0],snap["integration"])
        for teacher,key in ((False,"learner"),(True,"teacher")):
            a,_=m.future(e,snap,actor,teacher);repeat,_=m.future(e,snap,actor,teacher)
            assert_native_replay(self,a,repeat,b[key],discrete=("status","controls","native_substeps","step_pairs"),numeric={"progress_m":.001,"start_upright":.001,"final_upright":.001,"min_upright":.001,"edge_m":.001,"nonfoot_N":1.,"max_normal_N":1.})
if __name__=="__main__":unittest.main()
