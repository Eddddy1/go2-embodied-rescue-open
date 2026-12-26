# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
import torch
from training_public.terrain_getup_student_v06 import C,load
class StudentTests(unittest.TestCase):
    def test_group_disjoint(self):
        groups=[set(C[k]) for k in ("train","dagger","validation","test")]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        self.assertFalse(set.union(*groups)&set(range(60620,60642)))
    def test_checkpoint(self):
        root=Path(__file__).resolve().parents[1]
        for name in ("terrain_getup_student_v06.npz","terrain_getup_student_dagger_v06.npz"):
            self.assertEqual(load(root/"models"/name)(torch.zeros(1,45)).shape,(1,12))
if __name__=="__main__":unittest.main()
