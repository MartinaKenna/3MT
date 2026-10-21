"""Tracking code.

We are using online trackers based on the tracking-by-detection pipeline.
"""

import logging
from boxmot import BotSort
from pathlib import Path
import numpy as np

# Disable unnecessary tracker logging
logging.getLogger('boxmot').setLevel(logging.WARNING)

class Tracker:
    """Tracker base class for the perception pipeline."""

    def update(self, frame, detections):
        """Update tracker state with new detection.

        Pass both frame and detections os the frame can be used to extract
        appearence embeddings.
        """
        pass


class BotSortTracker(Tracker):
    """Tracker base class for the perception pipeline."""

    def __init__(self):
        self.tracker = BotSort(
            reid_weights=Path('models/osnet_x0_25_msmt17.pt'),
            device='cuda:0',
            half=False,
        )

    def update(self, frame, detections):
        dets = []
        for box, conf in detections:
            x1, y1, x2, y2 = map(int, box)
            dets.append([x1, y1, x2, y2, conf, 0])
        dets = np.array(dets, dtype=np.float32)
        return self.tracker.update(dets, frame)


