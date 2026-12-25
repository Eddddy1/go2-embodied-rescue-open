# SPDX-License-Identifier: Apache-2.0
import importlib.util
import unittest

@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("onnx"),"optional training dependencies")
class TrainingModels(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(4)
        torch.set_num_threads(1)
    def test_support_and_gradients(self):
        import torch
        from sim.v12.support_perception import SupportPerception
        net=SupportPerception()
        logits=net(torch.zeros(2,189),torch.rand(2,3,64,64))
        self.assertEqual(logits.shape,(2,9))
        loss=torch.nn.functional.cross_entropy(logits.reshape(-1,3),torch.tensor([0,1,2,0,1,2]))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
    def test_gru_and_heading_shapes(self):
        import torch
        from sim.v12.navigation_gru import NavSequence
        from sim.v12.heading_navigation import HeadingNavSequence
        nav=NavSequence()
        c,stop,stage,vel=nav(torch.zeros(2,6,214))
        self.assertEqual(c.shape,(2,6,3));self.assertEqual(stop.shape,(2,6))
        self.assertEqual(stage.shape,(2,6,13));self.assertEqual(vel.shape,(2,6,2))
        h=HeadingNavSequence(stable_direction=True)
        c,stop,stage,vel,ref=h(torch.zeros(2,6,216))
        self.assertEqual(ref.shape,(2,6,2));self.assertTrue(torch.isfinite(c).all())
    def test_net2wider_parity(self):
        import torch
        from sim.v12.support_perception import SupportPerception
        from training_public.net2wider import widen
        source=SupportPerception().image.double().eval()
        expanded=widen(source,channels=(24,48,64))
        probe=torch.rand(4,3,64,64,dtype=torch.float64)
        with torch.no_grad():error=float((source(probe)-expanded(probe)).abs().max())
        self.assertLess(error,1e-10)
    def test_giou_loss_disjoint_has_gradient(self):
        import torch
        from training_reference.target_adapter.fit_box_giou import giou_loss
        p=torch.tensor([[0.,0.,1.,1.]],requires_grad=True)
        t=torch.tensor([[2.,2.,3.,3.]])
        loss=giou_loss(p,t).mean();loss.backward()
        self.assertGreater(float(loss),1.)
        self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.abs().sum()),0.)
