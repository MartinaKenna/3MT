"""Tracking code.

We are using online trackers based on the tracking-by-detection pipeline.
"""

import torch
import logging
from boxmot import BotSort
from boxmot.structures import Boxes, Detections
from pathlib import Path
import numpy as np


# Disable unnecessary tracker logging
logging.getLogger('boxmot').setLevel(logging.WARNING)

class Tracker:
    """Tracker base class for the perception pipeline."""

    def __init__(self, patience):
        pass

    def update(self, frame, detections):
        """Update tracker state with new detection.

        Pass both frame and detections os the frame can be used to extract
        appearence embeddings.
        """
        pass


class BotSortTracker(Tracker):
    """Tracker base class for the perception pipeline."""

    def __init__(self, patience):
        self.tracker = BotSort(
            device='cuda:0',
            half=False,
            track_buffer=patience
        )

    def update(self, frame, detections, embeddings):
        t = lambda a, dt: torch.as_tensor(a, dtype=dt).cpu().contiguous()
        dets = Detections(
            geometry=Boxes(t(detections[:, :4], torch.float32)),
            scores=t(detections[:, 4], torch.float32),
            class_ids=t(detections[:, 5], torch.int64),
            sample_id='placeholder',
            embeddings=t(embeddings, torch.float32)
        )
        tracks = self.tracker.update(dets, frame)
        return tracks.to_aabb_rows().numpy()


class GroundTruthTracker(Tracker):
    """Tracker that returns the ground truth instead of tracking detections.

    Useful to test downstream modules in 'pseudo'-isolation.

    Basically, the matching comes from free. We only have to manage the trackers.
    Parience is tricky because a real identity within a camera could be broken up into two
    or more tracks if the subject disappears for more than PATIENCE frames.
    Hence, this tracker should be viewed as a very good real tracker, not as a perfect gt tracker.
    """

    def __init__(self, patience):
        self.patience = patience
        self.tracks = {}  # person id -> (track id, last frame seen)
        self.next_track_id = 0

    def update(self, frame_idx, gt):
        # Forget the people lost for too long
        self.tracks = {p: t for p, t in self.tracks.items() if frame_idx - t[1] <= self.patience}

        rows = []
        for det_idx, (person_id, box) in enumerate(gt):
            if person_id not in self.tracks:
                self.tracks[person_id] = (self.next_track_id, frame_idx)
                self.next_track_id += 1
            track_id = self.tracks[person_id][0]
            self.tracks[person_id] = (track_id, frame_idx)
            rows.append([*box, track_id, 1.0, 0, det_idx])
        return np.array(rows, dtype=np.float32).reshape(-1, 8)
