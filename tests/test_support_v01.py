# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
import numpy as np
import torch
from training_public.support_v01 import labels,measure
from training_public.support_v01_inference import load_support,classify

class SupportTests(unittest.TestCase):
    def test_geometry(self):
        np.testing.assert_array_equal(labels([0,0],0,[2,2],[]),[1,1,1])
        self.assertEqual(labels([0,0],0,[2,2],[(.55,0,.10,.10,.12)])[1],0)
        self.assertEqual(labels([1.5,0],0,[2,2],[])[1],2)
    def test_abstain(self):
        y=np.array([[0,1,2]]);p=np.array([[[.1,.8,.1],[.1,.8,.1],[.1,.8,.1]]])
        r=measure(y,p,.9)
        self.assertEqual(r["unsafe_false_supported_count"],0)
        self.assertEqual(r["supported_recall"],0)
    def test_weights(self):
        root=Path(__file__).resolve().parents[1]
        model=load_support(root/"models/support_v01_weights.npz")
        result,p=classify(model,torch.zeros(2,189),torch.zeros(2,3,64,64),1.01)
        self.assertEqual(tuple(p.shape),(2,3,3))
        self.assertFalse(torch.any(result==1))
if __name__=="__main__":unittest.main()
