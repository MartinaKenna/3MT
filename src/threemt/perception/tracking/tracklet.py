"""Tracklet objects and TrackletBuilder ojects.

Initialize and update tracklets.
"""

from dataclasses import dataclass, field 
import numpy as np


@dataclass
class Tracklet:
    camera_id: str
    track_id: int
    frame_ids: list[int] = field(default_factory=list) 
    boxes: list[np.ndarray] = field(default_factory=list)
    confs: list[float] = field(default_factory=list)
    embeddings: list[np.ndarray] = field(default_factory=list)

    def add(self, frame_id, box, conf, emb):
        self.frame_ids.append(frame_id)
        self.boxes.append(box)
        self.confs.append(conf)
        self.embeddings.append(emb)
    
    @property
    def appearence(self):
        e = np.stack(self.embeddings)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        m = e.mean(axis=0)
        return m / np.linalg.norm(m)


class TrackletBuilder:
    def __init__(self, camera_id, patience):
        self.camera_id = camera_id
        self.patience = patience
        self.active = {}

    def update(self, frame_id, tracks, embeddings):
        for x1, y1, x2, y2, id, conf, cls, det_ind in tracks:
            det_ind = int(det_ind)
            emb = embeddings[det_ind]
            box = np.array([x1, y1, x2, y2], dtype=np.float32)
            if id not in self.active:
                self.active[id] = Tracklet(self.camera_id, id)
            self.active[id].add(frame_id, box, conf, emb)

        stale_ids = [
            id 
            for id, track in self.active.items() 
            if frame_id - track.frame_ids[-1] > self.patience
        ]
        for id in stale_ids:
            self.finish(id)

    def close(self):
        for id in list(self.active):
            self.finish(id)

    def finish(self, id):
        tracklet = self.active.pop(id)
        pass
