"""Camera client.

Used by the matcher to pull tracklet data from the cameras.
"""

import base64
import cv2
import httpx
import numpy as np


class CameraClient:
    """Client for the camera server.

    Implements context manager protocol.
    """

    def __init__(self, url, timeout=10.0):
        self.url = url
        self.http = httpx.Client(base_url=url, timeout=timeout)


    # Endpoints

    def health(self):
        """Do health check."""
        response = self.http.get("/health")
        response.raise_for_status()
        return response.json()


    def get_tracklet(self, track_id):
        """Fetch a tracklet."""
        response = self.http.get(f"/tracklets/{int(track_id)}")
        if response.status_code == 404:
            return None
        response.raise_for_status()

        tracklet = response.json()
        for d in tracklet["detections"]:
            d["box"] = np.asarray(d["box"], dtype=np.float32)
            d["embedding"] = np.asarray(d["embedding"], dtype=np.float32)
            if d["crop"] is not None:
                jpeg = np.frombuffer(base64.b64decode(d["crop"]), dtype=np.uint8)
                d["crop"] = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        return tracklet


    # Context manager protocol

    def close(self):
        """Close http connection."""
        self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class CameraPool:
    """Manage multiple camera clients.

    Implements context manager protocol.
    """

    def __init__(self):
        self.clients = {} # Lazy init

    def get_tracklet(self, camera_url, track_id):
        """Fetch a tracklet from its camera."""
        if camera_url not in self.clients:
            self.clients[camera_url] = CameraClient(camera_url)
        return self.clients[camera_url].get_tracklet(track_id)


    # Context manager protocol

    def close(self):
        """Close all camera clients."""
        for client in self.clients.values():
            client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
