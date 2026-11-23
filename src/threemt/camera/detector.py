"""Detection code."""

from ultralytics import YOLO
import numpy as np
import random
import time

class Detector:
    """Base class for pedestrian detectors for the perception pipeline."""

    def detect(self, idx, frame):
        """Detect the people in frame idx.

        Return a float32 array with one row [x1, y1, x2, y2, conf, cls] per detection.
        """
        pass


class GroundTruthDetector(Detector):
    """Detector that returns the ground truth boxes, with the gt id appended to each row."""

    def __init__(self, gt):
        self.gt = gt

    def detect(self, idx, frame):
        height, width = frame.shape[:2]
        rows = []
        for gt_id, (x1, y1, x2, y2) in self.gt[idx]:
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
            if x2 > x1 and y2 > y1:
                rows.append([x1, y1, x2, y2, 1.0, 0, gt_id])
        return np.array(rows, dtype=np.float32).reshape(-1, 7)

class YOLODetector(Detector):
    """COCO-trained YOLO26-Small implementation of Detector."""

    def __init__(self, weights="models/yolo26n.pt", imgsz=640, conf=0.25):
        self.model = YOLO(weights, task='detect')
        self.imgsz = imgsz
        self.conf = conf

    def detect(self, idx, frame):
        results = self.model(
            frame,
            classes=[0],
            verbose=False,
            imgsz=self.imgsz,
            conf=self.conf
        )
        return results[0].boxes.data.cpu().numpy().astype(np.float32)


class LatencyDetector(Detector):
    """Detector wrapper that simulates latency."""

    def __init__(self, inner, latency, jitter=0.1):
        """Args:
            inner: wrapped detector
            latency: base total latency of the detection operation
            jitter: jitter of the latency
        """
        self.inner = inner
        self.latency = latency
        self.jitter = jitter

    def detect(self, idx, frame):
        start = time.perf_counter()
        detections = self.inner.detect(idx, frame)
        target = self.latency * random.uniform(1 - self.jitter, 1 + self.jitter)
        elapsed = time.perf_counter() - start
        if elapsed < target:
            time.sleep(target - elapsed)
        return detections
