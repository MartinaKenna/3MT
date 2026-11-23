from boxmot.reid.core.runtime import ReID as BoxmotReID
from pathlib import Path
import numpy as np
import random
import time
from boxmot.reid.backends import tensorrt_backend

# monkey patch preventing boxmot from installing useless dependencies
tensorrt_backend.ensure_reid_backend_requirements = lambda *args, **kwargs: None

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


class LatencyReID(ReID):
    """ReID wrapper that simulates latency."""

    def __init__(self, inner, latency, jitter=0.1):
        """Args:
            inner: wrapped ReID
            latency: base total latency of the embedding operation
            jitter: jitter of the latency
        """
        self.inner = inner
        self.latency = latency
        self.jitter = jitter

    def embed(self, frame, boxes):
        start = time.perf_counter()
        embeddings = self.inner.embed(frame, boxes)
        target = self.latency * random.uniform(1 - self.jitter, 1 + self.jitter)
        elapsed = time.perf_counter() - start
        if elapsed < target:
            time.sleep(target - elapsed)
        return embeddings
