import tempfile
import unittest
from pathlib import Path
import numpy as np
from training_public.terrain_getup_v05 import C, CONDITIONS, LO, HI, load, mirrored, summary

class RecoveryContractTests(unittest.TestCase):
    def test_mirror_involution(self):
        x=np.linspace(-.5,.5,12)
        np.testing.assert_allclose(mirrored(mirrored(x)),x)
    def test_disjoint_seeds(self):
        sets=[set(C[k+"_seeds"]) for k in ("train","validation","test")]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
    def test_checkpoint_bounds_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"q.npz"
            q=np.stack([(LO+HI)/2, (LO+HI)/2])
            np.savez(p,keyframes=q)
            np.testing.assert_allclose(load(p),q)
            np.savez(p,keyframes=q+10)
            with self.assertRaises(ValueError):
                load(p)
    def test_metrics_are_separated(self):
        rows=[{"condition":c,"success":i==0} for i,c in enumerate(CONDITIONS)]
        self.assertEqual(summary(rows)["all"],{"success":1,"n":3})
        self.assertEqual(summary(rows)["side_left"]["success"],0)

class DynamicRecoveryContractTests(unittest.TestCase):
    def test_dynamic_checkpoint_and_disjoint_seeds(self):
        from training_public.terrain_getup_dynamic_v05 import C,LO,HI,load
        sets=[set(C[k+"_seeds"]) for k in ("train","validation","test")]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"dynamic.npz"
            q=np.stack([(LO+HI)/2]*3)
            np.savez(p,keyframes=q)
            np.testing.assert_allclose(load(p),q)
            np.savez(p,keyframes=q[:2])
            with self.assertRaises(ValueError):
                load(p)

class PPORecoveryContractTests(unittest.TestCase):
    def test_actor_numeric_roundtrip(self):
        import torch
        from training_public.terrain_getup_ppo_v05 import Actor,load,save
        torch.manual_seed(1)
        a=Actor()
        x=torch.zeros(2,48)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"actor.npz"
            save(a,p)
            with torch.no_grad():
                np.testing.assert_allclose(load(p)(x).numpy(),a(x).numpy())
            np.savez(p,not_actor=np.zeros(2))
            with self.assertRaises(ValueError):
                load(p)
