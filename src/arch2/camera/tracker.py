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

    def update(self, idx, frame, detections, embeddings):
        """Update the tracker with the detections of frame idx and their reid embeddings."""
        pass


class BotSortTracker(Tracker):
    """BoT-SORT tracker."""

    def __init__(self, patience):
        self.tracker = BotSort(
            device='cuda:0',
            half=False,
            track_buffer=patience
        )

    def update(self, idx, frame, detections, embeddings):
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
    """Tracker of the GroundTruthDetector's detections, which tracks them by their gt id."""

    def __init__(self, patience):
        self.patience = patience
        self.tracks = {}  # gt id -> (track id, last frame seen)
        self.next_track_id = 0

    def update(self, idx, frame, detections, embeddings):
        # Forget the gt ids lost for too long
        self.tracks = {gt_id: t for gt_id, t in self.tracks.items() if idx - t[1] <= self.patience}

        rows = []
        for det_idx, (x1, y1, x2, y2, conf, cls, gt_id) in enumerate(detections):
            if gt_id not in self.tracks:
                self.tracks[gt_id] = (self.next_track_id, idx)
                self.next_track_id += 1
            track_id = self.tracks[gt_id][0]
            self.tracks[gt_id] = (track_id, idx)
            rows.append([x1, y1, x2, y2, track_id, conf, cls, det_idx])
        return np.array(rows, dtype=np.float32).reshape(-1, 8)
