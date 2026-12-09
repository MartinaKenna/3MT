"""Optional appearance discontinuity guard before pooling gait evidence.

No identity labels are consumed. Splitting limits pooling across suspicious changes;
it cannot recover the correct identity or reconnect fragments by itself.
"""

from dataclasses import asdict, dataclass, replace
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from agents.models import LocalTrack


@dataclass(frozen=True)
class SegmentConfig:
    minimum_similarity: float = .6
    maximum_gap_seconds: float = 1.0
    prototype_update: float = .1

    def __post_init__(self):
        if not all(math.isfinite(v) and 0 < v <= 1 for v in (self.minimum_similarity, self.prototype_update)):
            raise ValueError('Segment similarity and update must be in (0, 1]')
        if not math.isfinite(self.maximum_gap_seconds) or self.maximum_gap_seconds <= 0:
            raise ValueError('Segment maximum gap must be positive')


def appearance(image: np.ndarray, bbox: tuple) -> np.ndarray | None:
    """Hellinger-normalized HSV histogram from the central torso crop.

    Clothing color is only a same-camera continuity signal, not gait recognition.
    """
    x1,y1,x2,y2 = bbox
    width,height = x2-x1,y2-y1
    left=max(0,math.floor(x1+.2*width)); right=min(image.shape[1],math.ceil(x2-.2*width))
    top=max(0,math.floor(y1+.15*height)); bottom=min(image.shape[0],math.ceil(y1+.7*height))
    if right-left < 3 or bottom-top < 3:
        return None
    crop=cv2.cvtColor(image[top:bottom,left:right],cv2.COLOR_BGR2HSV)
    # Include value to distinguish dark and light clothing when saturation is low.
    histogram=np.histogramdd(crop.reshape(-1,3),bins=(8,4,4),range=((0,180),(0,256),(0,256)))[0].ravel()
    return np.sqrt(histogram/histogram.sum())


def segment_boundaries(samples, descriptors, config: SegmentConfig) -> list[dict]:
    """Compare each sample to the current segment's prototype; missing color abstains."""
    if len(samples)!=len(descriptors):
        raise ValueError('Each sample requires an aligned optional descriptor')
    events=[]; prototype=None
    for index,(sample,vector) in enumerate(zip(samples,descriptors)):
        gap=index > 0 and sample.timestamp-samples[index-1].timestamp > config.maximum_gap_seconds
        score=None if vector is None or prototype is None else float(np.clip(np.dot(vector,prototype),0,1))
        if index and (gap or (score is not None and score < config.minimum_similarity)):
            events.append(dict(index=index,frame=sample.frame_id,timestamp=sample.timestamp,
                               reason='time_gap' if gap else 'appearance_change',similarity=score))
            prototype=None
        if vector is not None:
            prototype=vector.copy() if prototype is None else (1-config.prototype_update)*prototype+config.prototype_update*vector
            prototype/=np.linalg.norm(prototype)
    return events


def split_tracks(tracks: list[LocalTrack], rows: list[dict], config: SegmentConfig):
    """Keep every original observed sample exactly once and retain explicit lineage."""
    descriptors={}
    for row in rows:
        path=Path(row['image'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['image_sha256']:
            raise ValueError(f'Image changed since detection: {path}')
        image=cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Cannot read image: {path}')
        for box in row['tracks']:
            descriptors[(row['camera'],box['local_track_id'],row['frame'])]=appearance(image,box['bbox'])
    next_ids={c:max(t.local_track_id for t in tracks if t.camera_id==c)+1 for c in {t.camera_id for t in tracks}}
    segmented=[]; lineage=[]; changes=[]; lookup={}
    for track in tracks:
        vectors=[descriptors[(track.camera_id,track.local_track_id,s.frame_id)] for s in track.samples]
        events=segment_boundaries(track.samples,vectors,config)
        cuts=[0]+[e['index'] for e in events]+[len(track.samples)]
        for number,(start,end) in enumerate(zip(cuts,cuts[1:])):
            local_id=track.local_track_id if number==0 else next_ids[track.camera_id]
            if number:next_ids[track.camera_id]+=1
            samples=track.samples[start:end]
            segmented.append(replace(track,local_track_id=local_id,start_time=samples[0].timestamp,
                                     end_time=samples[-1].timestamp,samples=samples,embedding=None,
                                     evidence_ref=None,embedding_kind='unavailable'))
            lineage.append(dict(camera=track.camera_id,track_id=local_id,parent_track_id=track.local_track_id,
                                first_frame=samples[0].frame_id,last_frame=samples[-1].frame_id,samples=len(samples)))
            for sample in samples:lookup[(track.camera_id,track.local_track_id,sample.frame_id)]=local_id
            if number:changes.append(dict(events[number-1],camera=track.camera_id,parent_track_id=track.local_track_id,
                                         new_track_id=local_id))
    updated=[dict(row,tracks=[dict(box,local_track_id=lookup[(row['camera'],box['local_track_id'],row['frame'])])
                             for box in row['tracks']]) for row in rows]
    return segmented,updated,dict(config=asdict(config),input_tracks=len(tracks),output_tracks=len(segmented),
        boundaries=changes,lineage=lineage,observations_preserved=sum(len(t.samples) for t in segmented),
        note='Experimental same-camera continuity guard. Splits are not verified identity switches; no fragment linking or GT-based filtering.')
