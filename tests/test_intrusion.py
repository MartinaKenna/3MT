import os
from pathlib import Path
import unittest
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).resolve().parents[1]/'.yolo'))
try:
    import torch
    from crowd_detection.crowd_training import intrusion_loss
except ModuleNotFoundError:
    raise unittest.SkipTest('Optional training dependencies required')


class IntrusionTests(unittest.TestCase):
    def test_perfect_overlapping_boxes_have_zero_excess(self):
        full=torch.tensor([[0.,0,10,10],[5.,0,15,10]])
        ids=torch.tensor([0,1])
        self.assertEqual(float(intrusion_loss(full,full,full,ids)),0)
        self.assertGreater(float(intrusion_loss(full,full,full,ids,False)),0)

    def test_intrusion_gradient_and_scale(self):
        full=torch.tensor([[0.,0,10,10],[5.,0,15,10]])
        pred=torch.tensor([[0.,0,13,10]],requires_grad=True);ids=torch.tensor([0])
        loss=intrusion_loss(pred,full,full,ids);self.assertGreater(float(loss),0)
        loss.backward();self.assertTrue(torch.isfinite(pred.grad).all());self.assertGreater(float(pred.grad[0,2]),0)
        self.assertAlmostEqual(float(loss),float(intrusion_loss(pred*2,full*2,full*2,ids)),6)

    def test_empty_and_duplicate_assignments(self):
        full=torch.tensor([[0.,0,10,10],[5.,0,15,10]])
        pred=torch.tensor([[0.,0,13,10]])
        once=intrusion_loss(pred,full,full,torch.tensor([0]))
        twice=intrusion_loss(pred.repeat(2,1),full,full,torch.tensor([0,0]))
        self.assertEqual(float(once),float(twice))
        self.assertEqual(float(intrusion_loss(pred[:0],full,full,torch.tensor([],dtype=torch.long))),0)
