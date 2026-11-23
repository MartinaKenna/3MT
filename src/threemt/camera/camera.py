"""Camera agent entry point."""

import logging

import numpy as np

log = logging.getLogger(__name__)


class Camera:
    """Camera perception pipeline: detection, reID, tracking and tracklets."""

    def __init__(
        self,
        source,
        detector,
        reid_model,
        tracker,
        tracklet_builder,
        frame_store,
        visualizer=None,
        use_gt=False
    ):
        self.source = source
        self.detector = detector
        self.reid_model = reid_model
        self.tracker = tracker
        self.tracklet_builder = tracklet_builder
        self.frame_store = frame_store
        self.visualizer = visualizer
        self.use_gt = use_gt

    def step(self, idx, frame, gt):
        """Run perception step on a single frame of the source.

        With use_gt the detector is skipped and the tracker gets the ground truth.
        """
        # Save frame
        self.frame_store.write(idx, frame)

        if self.use_gt:
            # Clip the boxes to the frame and drop the ones left empty, so they can be cropped
            height, width = frame.shape[:2]
            clipped = [(person_id, (max(x1, 0), max(y1, 0), min(x2, width), min(y2, height))) for person_id, (x1, y1, x2, y2) in gt]
            gt = [(person_id, box) for person_id, box in clipped if box[2] > box[0] and box[3] > box[1]]
            boxes = np.array([box for _, box in gt], dtype=np.float32).reshape(-1, 4)
            reid_embeddings = self.reid_model.embed(frame, boxes)
            tracks = self.tracker.update(idx, gt)
        else:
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

    def run(self, log_every=100):
        """Run perception step on each frame of the source.

        Logs progress every `log_every` frames.
        """
        total = len(self.source)
        for count, (idx, frame, gt) in enumerate(self.source, start=1):
            self.step(idx, frame, gt)
            if count % log_every == 0 or count == total:
                log.info('Processed %d/%d frames', count, total)


if __name__ == "__main__":
    # Run the camera on a directory in the common frame format.

    import os
    import signal
    import threading

    from threemt.camera.source import FrameSource as Source
    from threemt.camera.frames import ImageFrameStore
    from threemt.camera.tracklet_store import TrackletStore
    from threemt.camera.detector import (YOLODetector as Detector, LatencyDetector as Latency)
    from threemt.camera.tracker import BotSortTracker as Tracker, GroundTruthTracker
    from threemt.camera.reid import OSNetReID, LatencyReID
    from threemt.camera.tracklet_builder import TrackletBuilder
    from threemt.camera.visualizer import Visualizer
    from threemt.tuple_center.client import TupleCenterClient
    from threemt.camera.server import create_app, start_server

    # Attach a stderr handler to the root logger
    # We set it here because this file is the camera entry point
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"))
    # Disable httpx logs
    logging.getLogger("httpx").setLevel(logging.WARNING)

    CAMERA_ID = os.environ['CAMERA_ID']
    SRC_PATH = os.environ['SRC_PATH']
    MODEL_PATH = os.environ['MODEL_PATH']
    DETECTOR_IMGSZ = int(os.environ['DETECTOR_IMGSZ'])
    DETECTOR_LATENCY = float(os.environ['DETECTOR_LATENCY'])
    USE_GT = os.environ['USE_GT'] == '1'
    REID_WEIGHTS = os.environ['REID_WEIGHTS']
    REID_LATENCY = float(os.environ['REID_LATENCY'])
    PATIENCE = int(os.environ['PATIENCE'])
    MAX_FRAMES = int(os.environ.get('MAX_FRAMES', '16'))
    OUTPUT_PATH = f'output/visualization/{CAMERA_ID}_annotated.mp4'
    FRAME_STORE_PATH = f'output/{CAMERA_ID}/frames'
    TRACKLET_STORE_PATH = f'output/{CAMERA_ID}/tracklets.db'
    TUPLE_CENTER_URL = os.environ["TUPLE_CENTER_URL"]
    CAMERA_PORT = int(os.environ.get('CAMERA_PORT', '8001'))

    source = Source(SRC_PATH)

    with (
        ImageFrameStore(path=FRAME_STORE_PATH) as frame_store,
        Visualizer(output_path=OUTPUT_PATH, fps=source.fps) as visualizer,
        TrackletStore(path=TRACKLET_STORE_PATH) as tracklet_store,
        TupleCenterClient(url=TUPLE_CENTER_URL) as tuple_center_client,
        # The tracker can recover a lost track slightly after PATIENCE frames:
        # the builder waits longer so that a finished tracklet never reappears
        TrackletBuilder(CAMERA_ID, 2 * PATIENCE, tracklet_store, tuple_center_client) as tracklet_builder,
    ):
        reid_model = LatencyReID(OSNetReID(weights=REID_WEIGHTS), REID_LATENCY)
        if USE_GT:
            detector = None
            tracker = GroundTruthTracker(patience=PATIENCE)
        else:
            detector = Latency(Detector(weights=MODEL_PATH, imgsz=DETECTOR_IMGSZ), DETECTOR_LATENCY)
            tracker = Tracker(patience=PATIENCE)

        # Start the camera HTTP server
        app = create_app(
            camera_id=CAMERA_ID,
            tracklet_store=tracklet_store,
            frame_store=frame_store,
            max_frames=MAX_FRAMES,
        )
        start_server(app, port=CAMERA_PORT)

        log.info('Running pipeline from src at %s, reading at %s fps', SRC_PATH, source.fps)
        log.info('Writing output to %s', OUTPUT_PATH)

        camera = Camera(
            source,
            detector,
            reid_model,
            tracker,
            tracklet_builder,
            frame_store=frame_store,
            visualizer=visualizer,
            use_gt=USE_GT
        )
        camera.run()

        # Flush the tracklets still open at the end of the video, so they are served too
        tracklet_builder.close()

        # Tell the tuple center that every tracklet of this camera has been sent
        tuple_center_client.done(CAMERA_ID)

        # Keep serving tracklets to the matcher until the container is stopped
        stop = threading.Event()
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        log.info('Pipeline finished, serving tracklets on port %d until stopped', CAMERA_PORT)
        stop.wait()
