import os
from pathlib import Path
import unittest
import unittest.mock
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).resolve().parents[1]/'.yolo'))
try:
    import torch
    from crowd_detection.crowd_training import VisibleOwnershipAssigner, pack_padded
    from ultralytics.utils.tal import TaskAlignedAssigner
except ModuleNotFoundError:
    raise unittest.SkipTest('Optional training dependencies required')


class VisibleOwnershipAssignerTests(unittest.TestCase):
    """Synthetic, training-free checks run before the GPU pilot in docs/research_log.md.
    Two GT full boxes overlap heavily (x in [40,100]); their visible boxes are disjoint
    (A: x<60, B: x>=80), leaving a real gap the assigner alone cannot see from full boxes."""

    def _setup(self):
        full=torch.tensor([[[0.,0.,100.,100.],[40.,0.,140.,100.]]])
        visible=torch.tensor([[[0.,0.,60.,100.],[80.,0.,140.,100.]]])
        labels=torch.zeros(1,2,1);mask_gt=torch.ones(1,2,1)
        xs=torch.arange(5.,140.,10.);anchors=torch.stack([xs,torch.full_like(xs,50.)],1)
        return full,visible,labels,mask_gt,anchors

    def test_reduces_mismatch_when_regression_is_uninformative(self):
        """If every anchor predicts the same box near A regardless of position (an undertrained
        regressor cannot yet separate A and B), plain TAL gives the whole shared region to A.
        VO-TAL's visible-box prior should recover some of B's side instead."""
        full,visible,labels,mask_gt,anchors=self._setup()
        n=len(anchors)
        scores=torch.full((1,n,1),4.)
        pred=torch.tensor([10.,10.,90.,90.]).view(1,1,4).expand(1,n,4).contiguous()
        base=TaskAlignedAssigner(topk=10,num_classes=1)
        vo=VisibleOwnershipAssigner(topk=10,num_classes=1,discount=0.1);vo.vis_bboxes=visible
        _,_,_,fg_base,idx_base=base(scores,pred,anchors,labels,full,mask_gt)
        _,_,_,fg_vo,idx_vo=vo(scores,pred,anchors,labels,full,mask_gt)
        shared=[i for i,x in enumerate(anchors[:,0].tolist()) if 40<=x<=100]
        expected=lambda i:0 if anchors[i,0]<70 else 1
        mismatch_base=sum(1 for i in shared if fg_base[0,i] and int(idx_base[0,i])!=expected(i))
        mismatch_vo=sum(1 for i in shared if fg_vo[0,i] and int(idx_vo[0,i])!=expected(i))
        self.assertLess(mismatch_vo,mismatch_base)

    def test_matches_plain_tal_when_regression_already_disambiguates(self):
        """If predicted boxes are already anchor-centered (regression already tells A and B apart),
        VO-TAL should not need to override the base assigner's choice."""
        full,visible,labels,mask_gt,anchors=self._setup()
        n=len(anchors)
        scores=torch.full((1,n,1),4.)
        pred=torch.stack([anchors[:,0]-15,anchors[:,1]-15,anchors[:,0]+15,anchors[:,1]+15],-1).unsqueeze(0)
        base=TaskAlignedAssigner(topk=10,num_classes=1)
        vo=VisibleOwnershipAssigner(topk=10,num_classes=1,discount=0.1);vo.vis_bboxes=visible
        _,_,_,fg_base,idx_base=base(scores,pred,anchors,labels,full,mask_gt)
        _,_,_,fg_vo,idx_vo=vo(scores,pred,anchors,labels,full,mask_gt)
        self.assertTrue(torch.equal(fg_base,fg_vo))
        self.assertTrue(torch.equal(idx_base[fg_base],idx_vo[fg_vo]))

    def test_pack_padded_matches_v8_preprocess_layout(self):
        """pack_padded must place each person's box at the same (image, slot) as
        v8DetectionLoss.preprocess does for the paired full-box targets, for the same batch_idx."""
        from ultralytics.utils.loss import v8DetectionLoss
        batch_idx=torch.tensor([0,0,1])
        cls=torch.zeros(3,1)
        full_xywh=torch.tensor([[.1,.1,.2,.2],[.3,.3,.1,.1],[.5,.5,.2,.2]])
        visible_px=torch.tensor([[1.,1.,2.,2.],[3.,3.,4.,4.],[5.,5.,6.,6.]])
        packed=torch.cat((batch_idx[:,None].float(),cls,full_xywh),1)
        padded_full=v8DetectionLoss.preprocess(unittest.mock.Mock(device='cpu'),packed,2,torch.tensor([10.,10.,10.,10.]))
        padded_visible=pack_padded(batch_idx,visible_px,2,'cpu')
        self.assertEqual(padded_full.shape[:2],padded_visible.shape[:2])
        nonzero_full=(padded_full.abs().sum(-1)>0)
        nonzero_visible=(padded_visible.abs().sum(-1)>0)
        self.assertTrue(torch.equal(nonzero_full,nonzero_visible))


if __name__=='__main__':
    unittest.main()
