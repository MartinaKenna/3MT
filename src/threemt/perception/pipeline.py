"""Run detection and tracking on source data."""

import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

class PerceptionPipeline:
    """Detection and tracking pipeline.

    Pass a source, a detector, a reID model, a tracker, and (optionally) 
    a visualizer at initalization time.
    The pipeline takes frames from the source and passes them to the detector.
    The resulting detections are passed to the tracker.
    The tracks computed by the tracker are passed to the visualizer.
    """

    def __init__(
        self, 
        source, 
        detector, 
        reid_model, 
        tracker, 
        tracklet_builder, 
        frame_store, 
        visualizer=None
    ):
        self.source = source
        self.detector = detector
        self.reid_model = reid_model
        self.tracker = tracker
        self.tracklet_builder = tracklet_builder
        self.frame_store = frame_store
        self.visualizer = visualizer

    def step(self, idx, frame):
        """Run perception step on a single frame of the source."""
        # Save frame
        self.frame_store.write(idx, frame)

        # Detect people
        detections = self.detector.detect(frame)

        # Compute reid embeddings
        boxes = detections[:, :4]
        reid_embeddings = self.reid_model.embed(frame, boxes) 

        # Update tracks
        tracks = self.tracker.update(frame, detections, reid_embeddings)

        # Update tracklet_builder
        self.tracklet_builder.update(idx, tracks, reid_embeddings)

        # Visualize tracks
        if self.visualizer is not None:
            self.visualizer.write(frame, tracks)

    def run(self):
        """Run perception step on each frame of the source."""
        for idx, frame in tqdm(self.source, total=len(self.source)):
            self.step(idx, frame)
