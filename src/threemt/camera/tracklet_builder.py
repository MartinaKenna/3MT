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
    def appearance(self):
        e = np.stack(self.embeddings)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        m = e.mean(axis=0)
        return m / np.linalg.norm(m)


class TrackletBuilder:
    """Initialize update and store tracklets.

    Implements context manager protocol.
    """

    def __init__(self, camera_id, patience, store, center):
        """Constructor."""
        self.camera_id = camera_id
        self.patience = patience
        self.store = store
        self.center = center
        self.active = {}
        # Patience counts processed frames: frames dropped to keep up in real time do not count
        self.updates = 0
        self.last_update = {}

    def update(self, frame_id, tracks, embeddings):
        """Update tracklets with new detectionrs."""
        self.updates += 1
        # Update existing tracklets or create new ones
        for x1, y1, x2, y2, id, conf, cls, det_ind in tracks:
            det_ind = int(det_ind)
            id = int(id)
            emb = embeddings[det_ind]
            box = np.array([x1, y1, x2, y2], dtype=np.float32)
            if id not in self.active:
                self.active[id] = Tracklet(self.camera_id, id)
            self.active[id].add(frame_id, box, conf, emb)
            self.last_update[id] = self.updates

        # Finish stale tracklets (regulated by patience)
        stale_ids = [
            id
            for id, track in self.active.items()
            if self.updates - self.last_update[id] > self.patience
        ]
        for id in stale_ids:
            self.finish(id)

    def close(self):
        """Finish all remaining trakclets.

        NB: Close the builder before you close the store.
        """
        for id in list(self.active):
            self.finish(id)

    def finish(self, id):
        """Pop tracklet from active set, write it to local storage and to tuple center."""
        tracklet = self.active.pop(id)
        self.store.write(tracklet)
        self.center.add_tracklet(
            camera_id=tracklet.camera_id,
            track_id=tracklet.track_id,
            start_frame=tracklet.frame_ids[0],
            end_frame=tracklet.frame_ids[-1],
            appearance=tracklet.appearance,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
