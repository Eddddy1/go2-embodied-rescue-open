# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest
from benchmark.fetch_assets import ROOT
from replay_contract import assert_native_replay
from training_public import terrain_reference_blend_v29b as b
from training_public import terrain_progress_correction_v29 as m
class ReferenceBlendTests(unittest.TestCase):
    def test_fresh_selection(self):
        sets=[set(b.C[k]) for k in ("train","validation","test")]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
        self.assertFalse(set.union(*sets)&set.union(*(set(m.C[k]) for k in ("train","validation","test"))))
        root=ROOT/"evidence/reference_blend_v29b";sel=json.loads((root/"selected.json").read_text());train=json.loads(lzma.decompress((root/"train.json.xz").read_bytes()))
        rows=train["arms"];k=max(("blend15","blend35"),key=lambda k:(rows[k]["summary"]["all"]["success"],-rows[k]["summary"]["all"]["risk"],rows[k]["summary"]["original"]["mean_progress_m"],rows[k]["summary"]["all"]["mean_progress_m"]))
        self.assertEqual(k,sel["train_arm"])
        for split in ("validation","test"):
            r=json.loads(lzma.decompress((root/(split+".json.xz")).read_bytes()))
            self.assertEqual(r["selected_alpha"],sel["alpha"])
    def test_actual_reference_blend_repeat(self):
        cache=ROOT/".asset_cache";ref=cache/"rough_reference_v04"
        if not (cache/"go2/go2.xml").exists() or not ref.exists():self.skipTest("fetch pinned native reference assets")
        root=ROOT/"evidence/reference_blend_v29b";rep=json.loads(lzma.decompress((root/"test.json.xz").read_bytes()))
        old=next((q for q in rep["arms"]["selected_blend"]["trials"] if q["success"]),rep["arms"]["selected_blend"]["trials"][0])
        task=(cache,b.fetch_reference(ref),old["seed"],old["flat"],"selected_blend",rep["selected_alpha"],ROOT/"models/terrain_progress_progress_aware_v29.npz")
        a=b.evaluate(task);repeat=b.evaluate(task)
        assert_native_replay(self,a,repeat,old,discrete=("status","success","onset","step_pairs","native_substeps","warning_count"),numeric={"progress_m":.001,"peak_body_edge_m":.001,"peak_obstacle_force_N":1.,"max_normal_force_N":1.})
if __name__=="__main__":unittest.main()
