"""Small controlled GPU experiment; no changes to agent architecture or installed packages."""
import argparse
from collections import defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent.parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.yolo'))
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.tal import TaskAlignedAssigner


def coverage(a,b):
    inter=(torch.minimum(a[:,None,2:],b[None,:,2:])-torch.maximum(a[:,None,:2],b[None,:,:2])).clamp(min=0).prod(-1)
    return inter/(b[:,2:]-b[:,:2]).clamp(min=0).prod(-1).clamp(min=1e-7)[None,:]


def center_repulsion_loss(pred, full, assigned):
    """Penalizes a predicted box's CENTER for sitting closer to a different, nearby person's GT
    center than that person's OWN true center already legitimately is -- unlike Repulsion Loss
    (Wang et al. 2018), which penalizes overlap/IoG between boxes, and unlike this function's own
    first version (see docs/research_log.md), which used a fixed absolute margin and destabilized
    training: with ~22 people/image in CrowdHuman, many true neighbor centers sit well inside any
    reasonable fixed margin, so an absolute threshold fights genuinely correct predictions for
    legitimately close people -- the same failure mode the excess-intrusion loss's "naive" ablation
    had for area overlap (E06), now understood to generalize to any fixed geometric threshold.
    This version mirrors intrusion_loss's GT-relative "excess" design instead: allowed distance is
    the true GT-to-GT center distance, so a prediction exactly at its own target has zero penalty
    regardless of how close two real people stand -- only DRIFT beyond that is penalized. Motivated
    by E06 (overlap-based training repulsion failed) vs E14 (center-distance-based NMS is the one
    statistically credible gain this session): this applies that same geometric criterion at
    training time, instead of only at inference."""
    if not len(pred) or len(full)<2: return pred.sum()*0
    pred_center=(pred[:,:2]+pred[:,2:])/2
    gt_center=(full[:,:2]+full[:,2:])/2
    diag=((full[:,2]-full[:,0])**2+(full[:,3]-full[:,1])**2).sqrt().clamp(min=1e-6)[assigned]
    observed_to_neighbor=(pred_center[:,None,:]-gt_center[None,:,:]).square().sum(-1).sqrt()/diag[:,None]
    allowed_to_neighbor=(gt_center[assigned][:,None,:]-gt_center[None,:,:]).square().sum(-1).sqrt()/diag[:,None]
    neighbors=assigned[:,None]!=torch.arange(len(full),device=pred.device)[None,:]
    # Bounded like intrusion_loss's [0,1] coverage ratio: an unbounded squared gap let a few
    # badly-placed early-training predictions (small `observed`, large `allowed`) dominate the
    # gradient and destabilize training (see docs/research_log.md for the two prior failed runs).
    penalty=(allowed_to_neighbor-observed_to_neighbor).clamp(min=0,max=1).square()*neighbors
    per_pred=penalty.sum(-1)/neighbors.sum(-1).clamp(min=1)
    sums=torch.zeros(len(full),device=pred.device).scatter_add(0,assigned,per_pred)
    counts=torch.zeros_like(sums).scatter_add(0,assigned,torch.ones_like(per_pred))
    return (sums/counts.clamp(min=1))[counts>0].mean()


def intrusion_loss(pred, full, visible, assigned, preserve=True):
    """Per-person mean excess neighbor coverage; exact full GT boxes incur zero excess."""
    if not len(pred) or len(full)<2: return pred.sum()*0
    valid=(visible[:,2:]>visible[:,:2]).all(-1)
    neighbors=(assigned[:,None]!=torch.arange(len(full),device=pred.device)[None,:]) & valid[None,:]
    observed=coverage(pred.float(),visible.float())
    allowed=coverage(full.float(),visible.float())[assigned] if preserve else torch.zeros_like(observed)
    penalty=(observed-allowed).clamp(min=0).square()*neighbors
    per_pred=penalty.sum(-1)/neighbors.sum(-1).clamp(min=1)
    sums=torch.zeros(len(full),device=pred.device).scatter_add(0,assigned,per_pred)
    counts=torch.zeros_like(sums).scatter_add(0,assigned,torch.ones_like(per_pred))
    return (sums/counts.clamp(min=1))[counts>0].mean()


class CrowdDataset(Dataset):
    def __init__(self,split,size=640,augment=False):
        self.rows=json.loads((ROOT/f'data/crowd_pilot/{split}.json').read_text());self.size=size;self.augment=augment
    def __len__(self): return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];image=cv2.imread(str(ROOT/'data/crowd_pilot'/row['image']))
        h,w=image.shape[:2];s=self.size;ratio=min(s/w,s/h);nw,nh=round(w*ratio),round(h*ratio)
        left,top=(s-nw)//2,(s-nh)//2
        canvas=np.full((s,s,3),114,dtype=np.uint8);canvas[top:top+nh,left:left+nw]=cv2.resize(image,(nw,nh))
        def box(raw):
            x,y,bw,bh=raw
            return [max(0,min(w,x))*nw/w+left,max(0,min(h,y))*nh/h+top,
                    max(0,min(w,x+bw))*nw/w+left,max(0,min(h,y+bh))*nh/h+top]
        full=[];visible=[];ignore=[]
        for gt in row['gtboxes']:
            b=box(gt['fbox'])
            if b[2]<=b[0] or b[3]<=b[1]:continue
            if gt['tag']!='person' or gt.get('extra',{}).get('ignore',0):ignore.append(b)
            else:full.append(b);visible.append(box(gt['vbox']))
        full,visible,ignore=[np.array(a,dtype=np.float32).reshape(-1,4) for a in (full,visible,ignore)]
        if self.augment and random.random()<.5:
            canvas=canvas[:,::-1].copy()
            for boxes in (full,visible,ignore): boxes[:,[0,2]]=s-boxes[:,[2,0]]
        xywh=full.copy();xywh[:,:2]=(full[:,:2]+full[:,2:])/2;xywh[:,2:]=full[:,2:]-full[:,:2]
        return dict(img=torch.from_numpy(canvas[:,:,::-1].transpose(2,0,1).copy()).float()/255,
                    bboxes=torch.from_numpy(xywh/s),full=torch.from_numpy(full),visible=torch.from_numpy(visible),
                    ignore=torch.from_numpy(ignore),id=row['ID'])


def collate(items):
    return dict(img=torch.stack([x['img'] for x in items]),
                bboxes=torch.cat([x['bboxes'] for x in items]),
                visible=torch.cat([x['visible'] for x in items]),
                cls=torch.zeros(sum(len(x['bboxes']) for x in items),1),
                batch_idx=torch.cat([torch.full((len(x['bboxes']),),i) for i,x in enumerate(items)]),
                items=items)


def pack_padded(batch_idx,boxes,batch_size,device):
    """Pad per-person pixel-space boxes into (batch_size, max_count, 4), matching v8DetectionLoss.preprocess's
    image/order layout exactly (same batch_idx, same offset arithmetic) without its xywh2xyxy rescaling."""
    if not len(batch_idx): return torch.zeros(batch_size,0,4,device=device)
    counts=torch.bincount(batch_idx,minlength=batch_size)
    out=torch.zeros(batch_size,int(counts.max()),4,device=device)
    offsets=torch.zeros(batch_size+1,dtype=torch.long,device=device)
    offsets.scatter_add_(0,batch_idx+1,torch.ones_like(batch_idx))
    offsets=offsets.cumsum(0)
    within=torch.arange(len(batch_idx),device=device)-offsets[batch_idx]
    out[batch_idx,within]=boxes.to(device)
    return out


class VisibleOwnershipAssigner(TaskAlignedAssigner):
    """TaskAlignedAssigner whose multi-claim conflict resolution prefers the ground-truth person whose
    *visible* box is spatially closest to the anchor, instead of picking purely by full-box CIoU overlap.
    Ownership is a continuous Gaussian on the (full-box-diagonal-normalized) distance from the anchor to
    the visible box, floored at `discount`, rather than a hard in/out test: a hard containment test starves
    heavily-occluded people whose visible box is tiny and may contain no anchors at all, which a smooth
    falloff still credits partially. `vis_bboxes` (same padded shape/order as gt_bboxes for the current
    forward call) must be set externally before invocation. Candidate generation, top-k selection and
    regression targets are unchanged; only the tie-break among anchors already claimed by >1 person differs."""

    def __init__(self,*args,discount=0.25,sigma=0.15,**kwargs):
        super().__init__(*args,**kwargs);self.discount=discount;self.sigma=sigma;self.vis_bboxes=None

    def _forward(self,pd_scores,pd_bboxes,anc_points,gt_labels,gt_bboxes,mask_gt):
        mask_pos,align_metric,overlaps=self.get_pos_mask(pd_scores,pd_bboxes,gt_labels,gt_bboxes,anc_points,mask_gt)
        ax,ay=anc_points[:,0],anc_points[:,1]
        vx1,vy1,vx2,vy2=self.vis_bboxes.unbind(-1)  # each (b, n_max_boxes)
        dx=(vx1.unsqueeze(-1)-ax).clamp(min=0)+(ax-vx2.unsqueeze(-1)).clamp(min=0)
        dy=(vy1.unsqueeze(-1)-ay).clamp(min=0)+(ay-vy2.unsqueeze(-1)).clamp(min=0)
        dist=(dx.square()+dy.square()).sqrt()  # (b, n_max_boxes, h*w)
        diag=((gt_bboxes[...,2]-gt_bboxes[...,0]).square()+(gt_bboxes[...,3]-gt_bboxes[...,1]).square()).sqrt().clamp(min=1e-6).unsqueeze(-1)
        closeness=torch.exp(-(dist/diag).square()/(2*self.sigma**2))
        ownership=overlaps*(self.discount+(1-self.discount)*closeness)
        target_gt_idx,fg_mask,mask_pos=self.select_highest_overlaps(mask_pos,ownership,self.n_max_boxes,align_metric)
        target_labels,target_bboxes,target_scores=self.get_targets(gt_labels,gt_bboxes,target_gt_idx,fg_mask)
        align_metric*=mask_pos;pos_align_metrics=align_metric.amax(dim=-1,keepdim=True)
        overlaps*=mask_pos;pos_overlaps=overlaps.amax(dim=-1,keepdim=True)
        align_metric.mul_(pos_overlaps).div_(pos_align_metrics+self.eps)
        norm_align_metric=align_metric.amax(-2).unsqueeze(-1)
        target_scores=target_scores*norm_align_metric
        return target_labels,target_bboxes,target_scores,fg_mask.bool(),target_gt_idx


class CrowdLoss(v8DetectionLoss):
    def __init__(self,model,weight=0.,preserve=True):
        super().__init__(model);self.weight=weight;self.preserve=preserve;self.last={}
    def __call__(self,preds,batch):
        if 'one2many' in preds: preds=preds['one2many']
        info,parts,_=self.get_assigned_targets_and_loss(preds,batch)
        fg,indices,targets,anchors,strides=info
        # Reproduce assignment normalization to suppress only ignored-background BCE.
        distributions=preds['boxes'].permute(0,2,1).contiguous()
        decoded=self.bbox_decode(anchors,distributions)*strides
        scores=preds['scores'].permute(0,2,1).contiguous()
        size=batch['img'].shape[-1]
        packed=torch.cat((batch['batch_idx'][:,None],batch['cls'],batch['bboxes']),1)
        gt=self.preprocess(packed,len(batch['items']),torch.tensor([size]*4,device=self.device))
        _,_,target_scores,_,_=self.assigner(scores.detach().sigmoid(),decoded.detach().to(gt.dtype),anchors*strides,
                                            gt[:,:,:1],gt[:,:,1:],gt[:,:,1:].sum(-1,keepdim=True)>0)
        denominator=target_scores.sum().clamp(min=1)
        extra=decoded.sum()*0
        for i,item in enumerate(batch['items']):
            ignored=item['ignore'].to(self.device)
            if len(ignored):
                points=anchors*strides
                mask=((points[:,None]>=ignored[None,:,:2]) & (points[:,None]<=ignored[None,:,2:])).all(-1).any(-1) & ~fg[i]
                correction=torch.nn.functional.binary_cross_entropy_with_logits(scores[i][mask],torch.zeros_like(scores[i][mask]),reduction='sum')
                parts[1]=parts[1]-correction/denominator*self.hyp.cls
            extra=extra+intrusion_loss(decoded[i][fg[i]],item['full'].to(self.device),item['visible'].to(self.device),indices[i][fg[i]],self.preserve)
        extra=extra/len(batch['items'])
        self.last=dict(base=float(parts.sum().detach()),aux=float(extra.detach()))
        return parts.sum()+self.weight*extra


class CRLLoss(CrowdLoss):
    """CrowdLoss with the excess-intrusion (overlap-based) auxiliary term replaced by
    center_repulsion_loss (center-distance-based). See center_repulsion_loss's docstring for the
    motivation: this is the one training-time mechanism this session has not yet tested that
    matches the geometric criterion (center distance, not overlap) behind the session's one
    statistically credible result (DIoU-NMS, docs/research_log.md E14)."""

    def __init__(self,model,weight=3.):
        super().__init__(model,weight,True)

    def __call__(self,preds,batch):
        if 'one2many' in preds: preds=preds['one2many']
        info,parts,_=self.get_assigned_targets_and_loss(preds,batch)
        fg,indices,targets,anchors,strides=info
        distributions=preds['boxes'].permute(0,2,1).contiguous()
        decoded=self.bbox_decode(anchors,distributions)*strides
        scores=preds['scores'].permute(0,2,1).contiguous()
        size=batch['img'].shape[-1]
        packed=torch.cat((batch['batch_idx'][:,None],batch['cls'],batch['bboxes']),1)
        gt=self.preprocess(packed,len(batch['items']),torch.tensor([size]*4,device=self.device))
        _,_,target_scores,_,_=self.assigner(scores.detach().sigmoid(),decoded.detach().to(gt.dtype),anchors*strides,
                                            gt[:,:,:1],gt[:,:,1:],gt[:,:,1:].sum(-1,keepdim=True)>0)
        denominator=target_scores.sum().clamp(min=1)
        extra=decoded.sum()*0
        for i,item in enumerate(batch['items']):
            ignored=item['ignore'].to(self.device)
            if len(ignored):
                points=anchors*strides
                mask=((points[:,None]>=ignored[None,:,:2]) & (points[:,None]<=ignored[None,:,2:])).all(-1).any(-1) & ~fg[i]
                correction=torch.nn.functional.binary_cross_entropy_with_logits(scores[i][mask],torch.zeros_like(scores[i][mask]),reduction='sum')
                parts[1]=parts[1]-correction/denominator*self.hyp.cls
            extra=extra+center_repulsion_loss(decoded[i][fg[i]],item['full'].to(self.device),indices[i][fg[i]])
        extra=extra/len(batch['items'])
        self.last=dict(base=float(parts.sum().detach()),aux=float(extra.detach()))
        return parts.sum()+self.weight*extra


class VCCSLoss(CrowdLoss):
    """Visible-Clean Classification Sampling. Chen et al. 2021 "Disentangle Your Dense Object
    Detector" (DDOD, ICCV) show that forcing one shared positive-anchor set to supervise BOTH
    classification and box regression hurts classification specifically, because the set is
    chosen for localization quality (CIoU-based align metric), not classification cleanliness.
    In crowded scenes this is concrete and measurable (see docs/research_log.md E07, E10): TAL's
    positive set for a person routinely includes anchors in the shared/ambiguous overlap region
    with a neighbor -- adequate for regression, but the anchor's own visible-box test (already
    built for VO-TAL) shows these anchors often sit outside that person's own visible region,
    i.e. on visually contaminated ground. E10 found the classification TARGET is not suppressed
    for crowded people (if anything it is mildly higher), yet measured INFERENCE confidence is --
    a genuine train/generalization gap consistent with DDOD's diagnosis, not a labeling artifact.

    This keeps box regression exactly as in plain CrowdLoss (the full TAL positive set, unchanged),
    and restricts the classification BCE target to the subset of those same positives whose anchor
    center falls inside their OWN assigned person's visible box ("clean"); anchors that are
    positive for regression but sit outside their own visible box ("dirty", still contribute to
    the box loss but not to classification) are excluded from the classification loss entirely,
    not just zero-targeted, matching how the existing ignore-region correction already excludes
    (not just zero-targets) ignored background anchors."""

    def __call__(self,preds,batch):
        if 'one2many' in preds:preds=preds['one2many']
        info,parts,_=self.get_assigned_targets_and_loss(preds,batch)
        fg,indices,targets,anchors,strides=info
        distributions=preds['boxes'].permute(0,2,1).contiguous()
        decoded=self.bbox_decode(anchors,distributions)*strides
        scores=preds['scores'].permute(0,2,1).contiguous()
        size=batch['img'].shape[-1]
        packed=torch.cat((batch['batch_idx'][:,None],batch['cls'],batch['bboxes']),1)
        gt=self.preprocess(packed,len(batch['items']),torch.tensor([size]*4,device=self.device))
        _,_,target_scores,_,_=self.assigner(scores.detach().sigmoid(),decoded.detach().to(gt.dtype),anchors*strides,
                                            gt[:,:,:1],gt[:,:,1:],gt[:,:,1:].sum(-1,keepdim=True)>0)
        points=anchors*strides
        clean_target_scores=target_scores.clone()
        count_mask=torch.ones_like(fg)
        extra=decoded.sum()*0
        dirty_total=fg.sum().clamp(min=1)
        dirty_count=torch.zeros((),device=self.device)
        for i,item in enumerate(batch['items']):
            visible=item['visible'].to(self.device)
            if len(visible) and fg[i].any():
                fg_idx=fg[i]
                owner=indices[i][fg_idx]
                fg_points=points[fg_idx]
                in_own_visible=((fg_points>=visible[owner][:,:2]) & (fg_points<=visible[owner][:,2:])).all(-1)
                dirty_rows=torch.nonzero(fg_idx,as_tuple=True)[0][~in_own_visible]
                clean_target_scores[i,dirty_rows]=0
                dirty_count=dirty_count+len(dirty_rows)
            ignored=item['ignore'].to(self.device)
            if len(ignored):
                mask=((points[:,None]>=ignored[None,:,:2]) & (points[:,None]<=ignored[None,:,2:])).all(-1).any(-1) & ~fg[i]
                count_mask[i]=count_mask[i] & ~mask
            extra=extra+intrusion_loss(decoded[i][fg[i]],item['full'].to(self.device),visible,indices[i][fg[i]],self.preserve)
        denominator=target_scores.sum().clamp(min=1)
        parts[1]=torch.nn.functional.binary_cross_entropy_with_logits(
            scores[count_mask],clean_target_scores[count_mask].to(scores.dtype),reduction='sum')/denominator*self.hyp.cls
        extra=extra/len(batch['items'])
        self.last=dict(base=float(parts.sum().detach()),aux=float(extra.detach()),dirty_fraction=float((dirty_count/dirty_total).detach()))
        return parts.sum()+self.weight*extra


class VCCSRandomLoss(VCCSLoss):
    """Ablation control for VCCSLoss: excludes the SAME per-image fraction of positive anchors
    from the classification loss, but chosen uniformly at random instead of by the visible-box
    criterion. If VCCS's gain (if any) comes specifically from the visible-region signal, this
    random-exclusion control should NOT reproduce it -- otherwise the effect would just be generic
    positive-set subsampling/regularization, not evidence that visibility is the right signal."""

    def __call__(self,preds,batch):
        if 'one2many' in preds:preds=preds['one2many']
        info,parts,_=self.get_assigned_targets_and_loss(preds,batch)
        fg,indices,targets,anchors,strides=info
        distributions=preds['boxes'].permute(0,2,1).contiguous()
        decoded=self.bbox_decode(anchors,distributions)*strides
        scores=preds['scores'].permute(0,2,1).contiguous()
        size=batch['img'].shape[-1]
        packed=torch.cat((batch['batch_idx'][:,None],batch['cls'],batch['bboxes']),1)
        gt=self.preprocess(packed,len(batch['items']),torch.tensor([size]*4,device=self.device))
        _,_,target_scores,_,_=self.assigner(scores.detach().sigmoid(),decoded.detach().to(gt.dtype),anchors*strides,
                                            gt[:,:,:1],gt[:,:,1:],gt[:,:,1:].sum(-1,keepdim=True)>0)
        points=anchors*strides
        clean_target_scores=target_scores.clone()
        count_mask=torch.ones_like(fg)
        extra=decoded.sum()*0
        for i,item in enumerate(batch['items']):
            visible=item['visible'].to(self.device)
            if len(visible) and fg[i].any():
                fg_idx=fg[i]
                owner=indices[i][fg_idx]
                fg_points=points[fg_idx]
                in_own_visible=((fg_points>=visible[owner][:,:2]) & (fg_points<=visible[owner][:,2:])).all(-1)
                n_dirty=int((~in_own_visible).sum())
                fg_rows=torch.nonzero(fg_idx,as_tuple=True)[0]
                dirty_rows=fg_rows[torch.randperm(len(fg_rows),device=self.device)[:n_dirty]] if n_dirty else fg_rows[:0]
                clean_target_scores[i,dirty_rows]=0
            ignored=item['ignore'].to(self.device)
            if len(ignored):
                mask=((points[:,None]>=ignored[None,:,:2]) & (points[:,None]<=ignored[None,:,2:])).all(-1).any(-1) & ~fg[i]
                count_mask[i]=count_mask[i] & ~mask
            extra=extra+intrusion_loss(decoded[i][fg[i]],item['full'].to(self.device),visible,indices[i][fg[i]],self.preserve)
        denominator=target_scores.sum().clamp(min=1)
        parts[1]=torch.nn.functional.binary_cross_entropy_with_logits(
            scores[count_mask],clean_target_scores[count_mask].to(scores.dtype),reduction='sum')/denominator*self.hyp.cls
        extra=extra/len(batch['items'])
        self.last=dict(base=float(parts.sum().detach()),aux=float(extra.detach()))
        return parts.sum()+self.weight*extra


class VCUWLoss(CrowdLoss):
    """Opposite-sign follow-up to VCCS (docs/research_log.md E12, falsified): instead of
    excluding ambiguous positives (regression-positive anchors outside their own visible box)
    from the classification loss, up-weight their contribution by `boost`, forcing the
    classifier to work harder on exactly the hard/visually-contaminated positives instead of
    removing them from its training signal. Box regression is unchanged (full TAL positive
    set, as in plain CrowdLoss); only the per-anchor classification loss weight changes."""

    def __init__(self,model,weight=0.,preserve=True,boost=3.0):
        super().__init__(model,weight,preserve);self.boost=boost

    def __call__(self,preds,batch):
        if 'one2many' in preds:preds=preds['one2many']
        info,parts,_=self.get_assigned_targets_and_loss(preds,batch)
        fg,indices,targets,anchors,strides=info
        distributions=preds['boxes'].permute(0,2,1).contiguous()
        decoded=self.bbox_decode(anchors,distributions)*strides
        scores=preds['scores'].permute(0,2,1).contiguous()
        size=batch['img'].shape[-1]
        packed=torch.cat((batch['batch_idx'][:,None],batch['cls'],batch['bboxes']),1)
        gt=self.preprocess(packed,len(batch['items']),torch.tensor([size]*4,device=self.device))
        _,_,target_scores,_,_=self.assigner(scores.detach().sigmoid(),decoded.detach().to(gt.dtype),anchors*strides,
                                            gt[:,:,:1],gt[:,:,1:],gt[:,:,1:].sum(-1,keepdim=True)>0)
        points=anchors*strides
        weight_map=torch.ones_like(target_scores[...,0])
        count_mask=torch.ones_like(fg)
        extra=decoded.sum()*0
        for i,item in enumerate(batch['items']):
            visible=item['visible'].to(self.device)
            if len(visible) and fg[i].any():
                fg_idx=fg[i]
                owner=indices[i][fg_idx]
                fg_points=points[fg_idx]
                in_own_visible=((fg_points>=visible[owner][:,:2]) & (fg_points<=visible[owner][:,2:])).all(-1)
                dirty_rows=torch.nonzero(fg_idx,as_tuple=True)[0][~in_own_visible]
                weight_map[i,dirty_rows]=self.boost
            ignored=item['ignore'].to(self.device)
            if len(ignored):
                mask=((points[:,None]>=ignored[None,:,:2]) & (points[:,None]<=ignored[None,:,2:])).all(-1).any(-1) & ~fg[i]
                count_mask[i]=count_mask[i] & ~mask
            extra=extra+intrusion_loss(decoded[i][fg[i]],item['full'].to(self.device),visible,indices[i][fg[i]],self.preserve)
        denominator=target_scores.sum().clamp(min=1)
        bce=torch.nn.functional.binary_cross_entropy_with_logits(scores,target_scores.to(scores.dtype),reduction='none').sum(-1)
        parts[1]=(bce*weight_map*count_mask.to(bce.dtype)).sum()/denominator*self.hyp.cls
        extra=extra/len(batch['items'])
        self.last=dict(base=float(parts.sum().detach()),aux=float(extra.detach()))
        return parts.sum()+self.weight*extra


class VOTALLoss(CrowdLoss):
    """CrowdLoss with the assigner swapped for VisibleOwnershipAssigner. Isolates the assignment-stage
    ownership change from the excess-intrusion regression penalty: preserve/weight keep their CrowdLoss
    meaning so this can be combined with the intrusion loss, but the pilot run uses weight=0 to test the
    assignment change alone first."""

    def __init__(self,model,weight=0.,preserve=True,discount=0.25):
        super().__init__(model,weight,preserve)
        base=self.assigner
        self.assigner=VisibleOwnershipAssigner(topk=base.topk,num_classes=base.num_classes,alpha=base.alpha,
                                                beta=base.beta,stride=base.stride,topk2=base.topk2,discount=discount)

    def __call__(self,preds,batch):
        batch_idx=batch['batch_idx'].long()
        self.assigner.vis_bboxes=pack_padded(batch_idx,batch['visible'],len(batch['items']),self.device)
        return super().__call__(preds,batch)


@torch.no_grad()
def predict(model,dataset):
    model.eval();rows=[]
    for batch in DataLoader(dataset,batch_size=4,collate_fn=collate,num_workers=0):
        raw=model(batch['img'].cuda())
        detections=non_max_suppression(raw,conf_thres=.05,iou_thres=.7,classes=[0],nc=80,max_det=300)
        for item,p in zip(batch['items'],detections):
            rows.append(dict(id=item['id'],predictions=p[:,:6].cpu().tolist(),full=item['full'].tolist(),visible=item['visible'].tolist(),ignore=item['ignore'].tolist()))
    return rows


def run(mode,seed,epochs,size,batch_size,weight,run_name=None,boost=3.):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    output=ROOT/'results/crowd_training'/(run_name or f'{mode}_seed{seed}');output.mkdir(parents=True,exist_ok=True)
    if (output/'config.json').exists() and json.loads((output/'config.json').read_text()).get('complete'):
        raise FileExistsError(f'Completed run already exists: {output}; use a new run name')
    model=YOLO(str(ROOT/'weights/yolo26n.pt')).model.cuda().float()
    model.model[-1].end2end=False
    for name,p in model.named_parameters():p.requires_grad_('dfl.conv' not in name)
    model.args=SimpleNamespace(**DEFAULT_CFG_DICT)
    if mode=='votal':criterion=VOTALLoss(model,0.,True)
    elif mode=='votal_excess':criterion=VOTALLoss(model,weight,True)
    elif mode=='vccs':criterion=VCCSLoss(model,0.,True)
    elif mode=='vccs_random':criterion=VCCSRandomLoss(model,0.,True)
    elif mode=='vcuw':criterion=VCUWLoss(model,0.,True,boost)
    elif mode=='crl':criterion=CRLLoss(model,weight)
    else:criterion=CrowdLoss(model,0 if mode=='baseline' else weight,mode!='naive')
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.0005)
    train=CrowdDataset('train',size,True);val=CrowdDataset('val',size)
    loader=DataLoader(train,batch_size=batch_size,shuffle=True,num_workers=0,collate_fn=collate)
    metadata=dict(mode=mode,seed=seed,epochs=epochs,imgsz=size,batch_size=batch_size,lambda_excess=criterion.weight,
      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      learning_rate=.0001,optimizer='AdamW',augmentations='horizontal flip only; fixed letterbox',
      ignore_policy='no background BCE for anchor centers inside ignored boxes; positives retained',
      torch=torch.__version__,gpu=torch.cuda.get_device_name(),precision='AMP float16',
      weights_sha256=hashlib.sha256((ROOT/'weights/yolo26n.pt').read_bytes()).hexdigest(),
      sample_sha256=hashlib.sha256((ROOT/'data/crowd_pilot/manifest.json').read_bytes()).hexdigest(),
      evaluation='development pilot, not official benchmark',head='pretrained 80-class one-to-many, person targets',complete=False)
    (output/'config.json').write_text(json.dumps(metadata,indent=2))
    history=[];start=time.perf_counter();scaler=torch.amp.GradScaler('cuda')
    for epoch in range(epochs):
        model.train();totals=defaultdict(float)
        for batch in loader:
            for key in ('img','bboxes','cls','batch_idx'):batch[key]=batch[key].cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                predictions=model(batch['img']);loss=criterion(predictions,batch)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            scaler.step(optimizer);scaler.update()
            for k,v in criterion.last.items():totals[k]+=v
        record=dict(epoch=epoch+1,**{k:v/len(loader) for k,v in totals.items()},elapsed_s=time.perf_counter()-start)
        history.append(record);(output/'history.json').write_text(json.dumps(history,indent=2));print(mode,seed,record,flush=True)
    torch.save(dict(state_dict=model.state_dict(),config=metadata),output/'last.pt')
    rows=predict(model,val);(output/'predictions.json').write_text(json.dumps(rows))
    metadata.update(complete=True,elapsed_s=time.perf_counter()-start,peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2)
    (output/'config.json').write_text(json.dumps(metadata,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=['baseline','excess','naive','votal','votal_excess','vccs','vccs_random','vcuw','crl'],required=True)
    parser.add_argument('--seed',type=int,default=17);parser.add_argument('--epochs',type=int,default=6)
    parser.add_argument('--imgsz',type=int,default=640);parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--weight',type=float,default=10.)
    parser.add_argument('--boost',type=float,default=3.,help='vcuw mode: classification-loss up-weight for anchors outside their own visible box')
    parser.add_argument('--name',help='Unique output directory name; existing completed runs are protected')
    args=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for this experiment')
    run(args.mode,args.seed,args.epochs,args.imgsz,args.batch,args.weight,args.name,args.boost)


if __name__=='__main__':main()
