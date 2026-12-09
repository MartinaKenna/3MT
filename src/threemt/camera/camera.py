"""Camera agent entry point."""

import logging

log = logging.getLogger(__name__)


def track_frame(idx, frame, detector, reid_model, tracker):
    """Detect, embed and track the people in frame idx.

    Return the tracks and the reid embeddings of the detections they index.
    """
    detections = detector.detect(idx, frame)
    reid_embeddings = reid_model.embed(frame, detections[:, :4])
    tracks = tracker.update(idx, frame, detections, reid_embeddings)
    return tracks, reid_embeddings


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

        tracks, reid_embeddings = track_frame(idx, frame, self.detector, self.reid_model, self.tracker)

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
        for count, (idx, frame, _) in enumerate(self.source, start=1):
            self.step(idx, frame)
            if count % log_every == 0:
                log.info('Processed %d frames, at frame %d/%d', count, idx + 1, total)


if __name__ == "__main__":
    # Run the camera on a directory in the common frame format.

    import os
    import signal
    import threading
    import time

    from threemt.camera.source import LiveSource, SyncedSource
    from threemt.camera.frames import ImageFrameStore
    from threemt.camera.tracklet_store import TrackletStore
    from threemt.camera.detector import (YOLODetector as Detector, LatencyDetector as Latency, GroundTruthDetector)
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
    DETECTOR_CONF = float(os.environ.get('DETECTOR_CONF', '0.25'))
    DETECTOR_LATENCY = float(os.environ['DETECTOR_LATENCY'])
    USE_GT = os.environ['USE_GT'] == '1'
    REID_WEIGHTS = os.environ['REID_WEIGHTS']
    REID_LATENCY = float(os.environ['REID_LATENCY'])
    PATIENCE = int(os.environ['PATIENCE'])
    MAX_FRAMES = int(os.environ['MAX_FRAMES'])
    OUTPUT_PATH = f'output/visualization/{CAMERA_ID}_annotated.mp4'
    FRAME_STORE_PATH = f'output/{CAMERA_ID}/frames'
    TRACKLET_STORE_PATH = f'output/{CAMERA_ID}/tracklets.db'
    TUPLE_CENTER_URL = os.environ["TUPLE_CENTER_URL"]
    CAMERA_PORT = int(os.environ.get('CAMERA_PORT', '8001'))
    SYNC_CAMERAS = os.environ['SYNC_CAMERAS'] == '1'

    # Synced cameras wait for each other at every frame through the tuple center (client opened below);
    # otherwise each camera plays live and drops the frames it cannot keep up with
    if SYNC_CAMERAS:
        source = SyncedSource(SRC_PATH, lambda idx: tuple_center_client.wait_frame(CAMERA_ID, idx))
    else:
        source = LiveSource(SRC_PATH)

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
            detector = GroundTruthDetector(source.gt)
            tracker = GroundTruthTracker(patience=PATIENCE)
        else:
            detector = Latency(Detector(weights=MODEL_PATH, imgsz=DETECTOR_IMGSZ, conf=DETECTOR_CONF), DETECTOR_LATENCY)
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
        )
        start = time.monotonic()
        camera.run()
        log.info(
            'Played %d frames in %.0f s (real time: %.0f s), dropped %d frames',
            len(source), time.monotonic() - start, len(source) / source.fps, source.dropped,
        )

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
