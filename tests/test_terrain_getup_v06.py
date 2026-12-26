# SPDX-License-Identifier: Apache-2.0
import unittest,tempfile
from pathlib import Path
import torch
from training_public.terrain_getup_curriculum_v06 import C
from training_public.terrain_getup_ppo_v05 import load
from training_public.terrain_getup_frnet_transfer_v06 import Actor,extract
class RecoveryV06Tests(unittest.TestCase):
    def test_actor(self):
        self.assertEqual(Actor()(torch.zeros(2,45)).shape,(2,12))
        root=Path(__file__).resolve().parents[1];self.assertEqual(load(root/"models/terrain_getup_curriculum_v06.npz")(torch.zeros(2,48)).shape,(2,12))
    def test_hash_reject_before_load(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.pt";p.write_bytes(b"invalid")
            with self.assertRaises(ValueError):extract(p,Path(d)/"bad.npz")
    def test_split(self):
        self.assertTrue(set(C["validation"]).isdisjoint(C["test"]))
if __name__=="__main__":unittest.main()
