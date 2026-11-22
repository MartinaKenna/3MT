from boxmot.reid.core.runtime import ReID as BoxmotReID
from pathlib import Path
import numpy as np

class ReID:
    """Abstract ReID class."""
    def embed(self, frame, boxes):
        pass

class OSNetReID(ReID):
    """OSNet ReID implementation."""

    def __init__(self, weights='models/osnet_x0_25_msmt17.pt'):
        self.model = BoxmotReID(weights=Path(weights), device='cuda:0', half=False).get_backend()
        
        # Find feature dimensionality
        dummy_frame = np.zeros((64, 64, 3), dtype=np.uint8)
        dummy_boxes = np.array([[0, 0, 64, 64]])
        self.feature_dim = self.model.get_features(dummy_boxes, dummy_frame).shape[1]

    def embed(self, frame, boxes):
        """Return one embedding per box, shape (len(boxes), feature_dim)."""
        if len(boxes) == 0:
            return np.empty((0, self.feature_dim), dtype=np.float32)
        return self.model.get_features(boxes, frame)
