"""Optional BoT-SORT appearance veto for all association stages. Kept separate from
appearance.py: these classes subclass ultralytics' BOTSORT/BOTrack at class-definition time,
so importing this module always pulls in ultralytics, unlike plain appearance scoring.

Native BoT-SORT can accept an IoU match despite disagreeing appearance because it
takes the minimum distance. This policy explicitly rejects that contradiction.
It may lose matches under occlusion/domain shift; it is opt-in and uncalibrated.
"""
import numpy as np
from ultralytics.trackers.bot_sort import BOTSORT, BOTrack
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.utils import matching
from ultralytics.trackers.utils.stracks import parse_bboxes



def appearance_veto(costs, tracks, detections, minimum_similarity, require_recent=False, gallery_quantile=None,
                    motion_gate_pixels=None, appearance_weight=0.0):
    costs=costs.copy()
    for i,track in enumerate(tracks):
        for j,detection in enumerate(detections):
            references=[track.smooth_feat]
            if require_recent:
                # The long moving average can conceal a rapid local ID swap.
                # Check the last accepted crop independently for continuity.
                references.append(track.curr_feat)
            if gallery_quantile is not None and getattr(track,'appearance_gallery',None):
                references.extend(track.appearance_gallery)
            similarities=[]
            for reference in references:
                if reference is None or detection.curr_feat is None:
                    continue
                denominator=np.linalg.norm(reference)*np.linalg.norm(detection.curr_feat)
                if denominator:
                    similarities.append(float(np.dot(reference,detection.curr_feat)/denominator))
            # Gallery features are a short history. Its lower quartile rejects a
            # new person while tolerating one occluded or corrupted old crop.
            score=min(similarities) if gallery_quantile is None else float(np.percentile(similarities,gallery_quantile))
            if similarities and appearance_weight:
                appearance_cost=1.0-max(similarities)
                costs[i,j]=(1-appearance_weight)*costs[i,j]+appearance_weight*appearance_cost
            # Weighted mode is a soft appearance cue.  Keep the historical
            # hard veto only for the opt-in binary policy (weight == 0).
            if similarities and not appearance_weight and score < minimum_similarity:
                costs[i,j]=1.
            if motion_gate_pixels is not None and hasattr(track, 'mean'):
                try:
                    predicted=np.asarray(track.mean[:2],dtype=float)
                    tlwh=np.asarray(detection.tlwh,dtype=float)
                    observed=tlwh[:2]+tlwh[2:4]/2
                    if np.linalg.norm(predicted-observed)>motion_gate_pixels:
                        costs[i,j]=1.
                except (AttributeError, TypeError, ValueError):
                    pass
    return costs


class GalleryBOTrack(BOTrack):
    """BOTrack that retains a bounded local appearance history."""
    def __init__(self,*args,gallery_size=0,**kwargs):
        super().__init__(*args,**kwargs)
        self.gallery_size=gallery_size
        self.appearance_gallery=[]
        self._remember(self.curr_feat)

    def _remember(self,feature):
        if feature is None or not self.gallery_size:return
        self.appearance_gallery.append(feature.copy())
        del self.appearance_gallery[:-self.gallery_size]

    def update(self,new_track,frame_id):
        super().update(new_track,frame_id)
        self._remember(new_track.curr_feat)

    def re_activate(self,new_track,frame_id,new_id=False):
        super().re_activate(new_track,frame_id,new_id)
        self._remember(new_track.curr_feat)


class ConservativeBoTSORT(BOTSORT):
    def __init__(self,args,minimum_similarity,require_recent=False,gallery_size=0,gallery_quantile=25.,motion_gate_pixels=None,appearance_weight=0.0):
        super().__init__(args)
        self.minimum_similarity,self.require_recent=minimum_similarity,require_recent
        self.gallery_size,self.gallery_quantile=gallery_size,gallery_quantile
        self.motion_gate_pixels=motion_gate_pixels
        self.appearance_weight=appearance_weight

    def init_track(self,results,img=None):
        if len(results)==0:return []
        boxes=parse_bboxes(results)
        features=self.encoder(img,boxes) if self.args.with_reid and self.encoder is not None and img is not None else [None]*len(results)
        return [GalleryBOTrack(xywh,score,cls,feature,gallery_size=self.gallery_size)
                for xywh,score,cls,feature in zip(boxes,results.conf,results.cls,features)]

    def get_dists(self,tracks,detections):
        return appearance_veto(super().get_dists(tracks,detections),tracks,detections,self.minimum_similarity,self.require_recent,
                               self.gallery_quantile if self.gallery_size else None,self.motion_gate_pixels,self.appearance_weight)

    def _second_association(self,pool,u_track,detections_second,activated,refind,lost):
        # Preserve the installed tracker's low-confidence stage, adding the same
        # appearance veto; get_dists would incorrectly fuse low confidence here.
        remaining=[pool[i] for i in u_track if pool[i].state==TrackState.Tracked]
        costs=appearance_veto(matching.iou_distance(remaining,detections_second),remaining,
                              detections_second,self.minimum_similarity,self.require_recent,
                              self.gallery_quantile if self.gallery_size else None,self.motion_gate_pixels,self.appearance_weight)
        matches,unmatched,_=matching.linear_assignment(costs,thresh=.5)
        self._apply_matches(matches,remaining,detections_second,activated,refind)
        for i in unmatched:
            remaining[i].mark_lost()
            lost.append(remaining[i])
