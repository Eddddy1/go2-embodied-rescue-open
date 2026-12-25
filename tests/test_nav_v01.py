import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from training_public.nav_v01 import GoalGRU, load_weights, save_weights, layout, rays_analytic, local_features

class NavV01Test(unittest.TestCase):
    def test_checkpoint_inference(self):
        model=load_weights(Path(__file__).resolve().parents[1]/"models/nav_v01.npz")
        with torch.no_grad():
            logits,h=model(torch.zeros(1,3,75))
        self.assertEqual(tuple(logits.shape),(1,3,24))
        self.assertTrue(torch.isfinite(logits).all())
    def test_checkpoint_rejects_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.npz"
            state={k:v.detach().numpy().copy() for k,v in GoalGRU().state_dict().items()}
            next(iter(state.values())).flat[0]=np.nan
            np.savez(p,**state)
            with self.assertRaises(ValueError):
                load_weights(p)
    def test_features(self):
        scan=rays_analytic([],np.array([0.,0.]),0.)
        self.assertEqual(scan.shape,(72,))
        self.assertEqual(local_features(scan,np.array([0.,0.]),0.,np.array([1.,0.])).shape,(75,))
