# SPDX-License-Identifier: Apache-2.0
import hashlib,io,lzma,json,unittest,zipfile
import numpy as np
from benchmark.fetch_assets import ROOT
from replay_contract import assert_native_replay
from training_public import terrain_progress_correction_v29 as m
from training_public.terrain_controllability_pack_v26 import read_pair
class ProgressCorrectionTests(unittest.TestCase):
    def test_budget_multitag_and_same_cache(self):
        root=ROOT/"evidence/progress_correction_v29";common=json.loads(lzma.decompress((root/"common.json.xz").read_bytes()));groups=[set(m.C[k]) for k in ("train","validation","test")]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        obs=[];act=[]
        for q in common["anchor_files"]:
            p=root/q["file"];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),q["sha256"])
            with np.load(p,allow_pickle=False) as z:obs.append(z["observations"]);act.append(z["actions"])
        self.assertEqual(m.digest(np.concatenate(obs)),common["anchor_obs_sha256"]);self.assertEqual(m.digest(np.concatenate(act)),common["anchor_action_sha256"])
        for arm in m.ARMS:
            r=json.loads(lzma.decompress((root/f"{arm}_training.json.xz").read_bytes()));self.assertEqual(r["attempts"],48);self.assertEqual(r["updates"],800);self.assertEqual(r["selection_reasons"]["uniform_reserved"],10)
            if arm=="progress_aware":
                for tag,n in common["candidate_tags"].items():self.assertGreaterEqual(r["selected_tags"].get(tag,0),min(n,2))
            for q in r["branches"]:
                if q["accepted"]:
                    self.assertTrue(q["pre_guard"]);self.assertTrue(m.useful(next(z for z in q["futures"] if z["option"]==q["chosen"]),q["futures"][0]))
            actor=m.load_actor(ROOT/f"models/terrain_progress_{arm}_v29.npz");self.assertEqual(actor(np.zeros(256,np.float32)).shape,(12,))
    def test_all_query_archives(self):
        root=ROOT/"evidence/progress_correction_v29/pairs";idx=json.loads((root/"index.json").read_text());n=0;pairs=0
        for q in idx["shards"]:
            p=root/q["file"];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),q["sha256"]);self.assertLess(p.stat().st_size,900000)
            with zipfile.ZipFile(p) as z:
                for member in q["members"]:
                    raw=z.read(member["file"]);self.assertEqual(hashlib.sha256(raw).hexdigest(),member["sha256"])
                    with np.load(io.BytesIO(raw),allow_pickle=False) as a:
                        self.assertEqual(len(a["option"]),member["rows"])
                        if member["rows"]:
                            self.assertTrue(np.isfinite(a["integration"]).all())
                            for k in range(4):
                                ii=np.flatnonzero(a["option"]==k)
                                if len(ii)>1:np.testing.assert_array_equal(a["integration"][ii[1:]],a["next_integration"][ii[:-1]])
                    n+=member["rows"];pairs+=1
        self.assertEqual(pairs,96);self.assertEqual(n,idx["rows"])
    def test_native_paired_future_replay(self):
        cache=ROOT/".asset_cache";ref=cache/"rough_reference_v04"
        if not (cache/"go2/go2.xml").exists() or not ref.exists():self.skipTest("fetch pinned native assets")
        root=ROOT/"evidence/progress_correction_v29";r=json.loads(lzma.decompress((root/"progress_aware_training.json.xz").read_bytes()))
        b=next(x for x in r["branches"] if x["futures"] is not None);p=r["manifest"][b["id"]];s=m.v26.from_json(p["snapshot"]);actor=m.load_actor(m.INIT);e=m.v23.new_probe(cache,m.fetch_reference(ref))
        with np.load(io.BytesIO(read_pair(root/"pairs",p["file"])),allow_pickle=False) as z:np.testing.assert_array_equal(z["integration"][0],s["integration"])
        for old in b["futures"]:
            a,_=m.future(e,s,actor,old["option"]);repeat,_=m.future(e,s,actor,old["option"])
            assert_native_replay(self,a,repeat,old,discrete=("option","status","controls","native_substeps","step_pairs","max_zero_support_controls"),numeric={"progress_m":.001,"start_upright":.001,"final_upright":.001,"min_upright":.001,"edge_m":.001,"nonfoot_N":1.,"max_normal_N":1.,"support_fraction":.01})
if __name__=="__main__":unittest.main()
