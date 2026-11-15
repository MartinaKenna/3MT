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


