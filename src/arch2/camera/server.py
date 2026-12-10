"""Data server of the camera, exposing the camera's local data over HTTP."""

import base64
import logging
import threading

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException

log = logging.getLogger(__name__)


def sample_detections(detections, max_frames):
    """Return at most max_frames detections, picked uniformly."""
    if len(detections) <= max_frames:
        return detections
    idx = np.linspace(0, len(detections) - 1, max_frames).round().astype(int)
    return [detections[i] for i in idx]


def create_app(camera_id, tracklet_store, frame_store, max_frames):
    """Build the camera FastAPI app."""
    app = FastAPI(title=f"Camera {camera_id}")

    @app.get("/health")
    def health():
        """Health check."""
        return {"status": "ok", "camera_id": camera_id}

    @app.get("/tracklets/{track_id}")
    def get_tracklet(track_id: int):
        """Return a tracklet with at most `max_frames` of its detections.

        The detections are picked uniformly over the tracklet.
        Each one comes with box, confidence, embedding, and a JPEG crop of the person.
        """
        tracklet = tracklet_store.get(track_id)
        if tracklet is None:
            raise HTTPException(status_code=404, detail="Unknown tracklet!")

        detections = sample_detections(tracklet["detections"], max_frames)

        # Build message
        embeddings = tracklet_store.get_embeddings(track_id, [d["frame"] for d in detections])
        for d in detections:
            d["embedding"] = embeddings[d["frame"]]
            crop = frame_store.read_crop(d["frame"], d["box"])
            if crop is None:
                d["crop"] = None
            else:
                ok, jpeg = cv2.imencode(".jpg", crop)
                # Encode bytes as base64 string
                d["crop"] = base64.b64encode(jpeg.tobytes()).decode("ascii")
        tracklet["detections"] = detections
        return tracklet

    return app


def start_server(app, port, host="0.0.0.0"):
    """Serve the app in a daemon thread.

    This set up allows camera perception to run while the server serves matcher calls in the background.
    """
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, name="camera-server", daemon=True)
    thread.start()
    log.info("Camera server listening on %s:%d", host, port)
    return thread
