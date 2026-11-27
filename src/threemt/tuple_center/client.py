"""Tuple center client.


Used by both camera and matcher agents to read and write into the center.
"""

import httpx
import numpy as np


class TupleCenterClient:
    """Tuple center client.

    Implements context manager protocol.
    """

    def __init__(self, url, timeout=120.0):
        self.http = httpx.Client(base_url=url, timeout=timeout)


    # Endpoints

    def health(self):
        """Do health check."""
        response = self.http.get("/health")
        response.raise_for_status() # Turn HTTP errors into Python exceptions
        return response.json()


    def add_tracklet(self, camera_id, track_id, start_frame, end_frame, appearance):
        """Share tracklet to tuple space."""
        response = self.http.post("/tracklets", json={
            "camera_id": camera_id,
            "track_id": int(track_id),
            "start_frame": int(start_frame),
            "end_frame": int(end_frame),
            "appearance": np.asarray(appearance, dtype=np.float32).tolist(),
        })
        response.raise_for_status()


    def add_belief(self, source, a, b, weight):
        """Post a belief about two tracklets."""
        response = self.http.post("/beliefs", json={
            "source": source,
            "a": a,
            "b": b,
            "weight": float(weight),
        })
        response.raise_for_status()


    def wait_frame(self, camera_id, frame):
        """Wait until every camera is ready to process the frame."""
        response = self.http.post("/frames", json={"camera_id": camera_id, "frame": int(frame)}, timeout=None)
        response.raise_for_status()


    def done(self, name):
        """Tell the center that a camera or the matcher is done."""
        response = self.http.post("/done", json={"name": name})
        response.raise_for_status()


    def status(self):
        """Ask who is still pending."""
        response = self.http.get("/status")
        response.raise_for_status()
        return response.json()


    def review(self):
        """Ask for tracklets matchings to review."""
        response = self.http.get("/review")
        response.raise_for_status()
        return response.json()


    # Context manager protocol

    def close(self):
        """Close http connnection."""
        self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
