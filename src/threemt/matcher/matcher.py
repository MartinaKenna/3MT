"""Matcher agent entry point."""

import logging
import time
import httpx

from threemt.camera.client import CameraClient

log = logging.getLogger(__name__)


class Matcher:
    """Matcher agent.

    The matcher periodically asks the tuple center for the edges to review.
    Implements context manager protocol.
    """

    def __init__(self, client, poll_interval, batch_size):
        # Tuple center client
        self.client = client

        self.poll_interval = poll_interval

        # Edges to process before asking for the list again
        self.batch_size = batch_size

        # One camera client per camera url
        self.cameras = {}

    def camera(self, url):
        """Return camera client."""
        if url not in self.cameras:
            self.cameras[url] = CameraClient(url)
        return self.cameras[url]

    def fetch_tracklet(self, ref):
        """Fetch tracklet from camera."""
        return self.camera(ref["camera_url"]).get_tracklet(ref["track_id"])


    def step(self):
        """Get review list and review batch."""
        edges = self.client.review()
        log.info('%d edges to review', len(edges))

        selected = self.select_edges(edges)
        log.info('%d edges to process', len(selected))

        for edge in selected:
            try:
                weight = self.process_edge(edge)
            except httpx.HTTPError as error:
                log.warning('Camera request failed for edge %s - %s: %s', edge["a"], edge["b"], error)
                continue
            self.client.add_belief("matcher", edge["a"], edge["b"], weight)

        return edges

    def process_edge(self, edge):
        """Return the matcher's belief weight for the edge."""
        a = self.fetch_tracklet(edge["a"])
        b = self.fetch_tracklet(edge["b"])
        if a is None or b is None:
            log.warning('Camera does not know a tracklet of edge %s - %s', edge["a"], edge["b"])
        else:
            log.info(
                'Pulled tracklets %s (%d detections) and %s (%d detections)',
                edge["a"]["track_id"], len(a["detections"]),
                edge["b"]["track_id"], len(b["detections"]),
            )
        # Prototype: confirm the belief of the center
        return edge["weight"]

    def select_edges(self, edges):
        """Select the edges to process."""
        # Prototype: select edges closer to 0
        return sorted(edges, key=lambda edge: abs(edge["weight"]))[:self.batch_size]

    def run(self):
        """Poll the tuple center forever."""
        while True:
            try:
                self.step()
            except httpx.HTTPError as error:
                log.warning('Tuple center request failed: %s', error)
            time.sleep(self.poll_interval)

    # Context manager protocol

    def close(self):
        """Close all camera clients."""
        for camera in self.cameras.values():
            camera.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


if __name__ == "__main__":
    import os

    from threemt.tuple_center.client import TupleCenterClient

    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"))
    # Disable httpx logs
    logging.getLogger("httpx").setLevel(logging.WARNING)

    TUPLE_CENTER_URL = os.environ["TUPLE_CENTER_URL"]
    POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "5"))
    BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "10"))

    with (
        TupleCenterClient(url=TUPLE_CENTER_URL) as client,
        Matcher(client, POLL_INTERVAL, BATCH_SIZE) as matcher,
    ):
        matcher.run()
