"""Detection code."""

from ultralytics import YOLO
import random
import time

class Detector:
    """Base class for pedestrian detectors for the perception pipeline."""

    def detect(self, frame):
        """Run inference on a frame.
        
        Return detections as a list of box coordinates and confidences
        [(xyxy, conf)...].
        """
        pass

class YOLODetector(Detector):
    """COCO-trained YOLO26-Small implementation of Detector."""

    def __init__(self, weights="models/yolo26n.pt", imgsz=640, conf=0.25):
        self.model = YOLO(weights, task='detect')
        self.imgsz = imgsz
        self.conf = conf

    def detect(self, frame):
        results = self.model(
            frame, 
            classes=[0], 
            verbose=False,
            imgsz=self.imgsz,
            conf=self.conf
        )
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        return [(coords, conf) for coords, conf in zip(xyxy, confs)]


class LatencyDetector(Detector):
    """Detector wrapper that simulates latency."""

    def __init__(self, inner, latency=1.2e-2, jitter=0.1):
        """Args:
            inner: wrapped detector
            latency: base total latency of the detection operation
            jitter: jitter of the latency
        """
        self.inner = inner
        self.latency = latency
        self.jitter = jitter

    def detect(self, frame):
        start = time.perf_counter()
        detections = self.inner.detect(frame)
        target = self.latency * random.uniform(1 - self.jitter, 1 + self.jitter)
        elapsed = time.perf_counter() - start
        if elapsed < target:
            time.sleep(target - elapsed)
        return detections
