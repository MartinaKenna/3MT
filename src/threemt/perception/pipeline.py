"""Run detection and tracking on source data."""

import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

class PerceptionPipeline:
    """Detection and tracking pipeline.

    Pass a source, a detector, a tracker, and (optionally) a visualizer
    at initalization time.
    The pipeline takes frames from the source and passes them to the detector.
    The resulting detections are passed to the tracker.
    The tracks computed by the tracker are passed to the visualizer.
    """

    def __init__(self, source, detector, tracker, visualizer=None):
        self.source = source
        self.detector = detector
        self.tracker = tracker
        self.visualizer = visualizer

    def step(self, idx, frame):
        """Run perception step on a single frame of the source."""
        detections = self.detector.detect(frame)
        tracks = self.tracker.update(frame, detections)
        if self.visualizer is not None:
            self.visualizer.write(frame, tracks)

    def run(self):
        """Run perception step on each frame of the source."""
        for idx, frame in tqdm(self.source, total=len(self.source)):
            self.step(idx, frame)
