import unittest
from training_public.terrain_guidance_v05 import C, MODES, metrics, feasible

class GuidanceTests(unittest.TestCase):
    @staticmethod
    def rows(statuses):
        return [{"terrain":m,"status":s,"progress_x_m":3.3 if s=="SUCCESS" else 1.0}
                for m in MODES for s in statuses[m]]
    def test_distinct_split_seeds(self):
        sets=[set(s for m in MODES for s in C[k][m]) for k in ("train","validation","test")]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
    def test_strict_baseline_gate(self):
        b=self.rows({m:["SUCCESS","STALL"] for m in MODES})
        good=self.rows({m:["SUCCESS","SUCCESS"] for m in MODES})
        bad=self.rows({"fixed":["SUCCESS","FALL"],"perturbed":["SUCCESS","SUCCESS"],"irregular":["SUCCESS","SUCCESS"]})
        self.assertTrue(feasible(good,[b,b]))
        self.assertFalse(feasible(bad,[b,b]))
        self.assertFalse(feasible(b,[b,b]))
        self.assertEqual(metrics(good)["all"]["SUCCESS"],6)
