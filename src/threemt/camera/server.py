"""Data server of the camera, exposing the camera's local data over HTTP."""

import logging
import threading

import uvicorn
from fastapi import FastAPI

log = logging.getLogger(__name__)


def create_app(camera_id):
    """Build the camera FastAPI app."""
    app = FastAPI(title=f"Camera {camera_id}")

    @app.get("/health")
    def health():
        """Health check."""
        return {"status": "ok", "camera_id": camera_id}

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
