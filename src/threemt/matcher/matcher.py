"""Matcher agent entry point."""

import logging
import time
import httpx
import os

log = logging.getLogger(__name__)


class Matcher:
    """Matcher agent.

    The matcher periodically asks the tuple center for the edges to review.
    For each selected edge it pulls the two tracklets from their cameras,
    scores them and posts the resulting belief.
    """

    def __init__(self, client, cameras, scorer, poll_interval, batch_size):
        # Tuple center client
        self.client = client
        # Camera pool, to pull tracklets
        self.cameras = cameras
        # Decides the belief weight of a pair of tracklets
        self.scorer = scorer

        # Interval before polling tracklets
        self.poll_interval = poll_interval
        # Edges to process before asking for the list again
        self.batch_size = batch_size

        # Shutdown condition
        self.done = False

    def step(self):
        """Get review list and review batch.

        When all cameras are done and there are no edges to review,
        tell the tuple center that the matcher is done.
        """
        cameras_done = self.client.status()["cameras_done"]
        edges = self.client.review()
        log.info('%d edges to review', len(edges))

        if cameras_done and not edges and not self.done:
            self.client.done("matcher")
            self.done = True
            log.info('All cameras are done and nothing is left to review')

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
        a = self.cameras.get_tracklet(edge["a"]["camera_url"], edge["a"]["track_id"])
        b = self.cameras.get_tracklet(edge["b"]["camera_url"], edge["b"]["track_id"])
        if a is None or b is None:
            log.warning('Camera does not know a tracklet of edge %s - %s', edge["a"], edge["b"])
            return edge["weight"]
        return self.scorer.score(a, b, edge["weight"])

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


if __name__ == "__main__":
    from threemt.camera.client import CameraPool
    from threemt.matcher.scorer import Scorer
    from threemt.matcher.solider import SoliderReID
    from threemt.tuple_center.client import TupleCenterClient

    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"))
    # Disable httpx logs
    logging.getLogger("httpx").setLevel(logging.WARNING)

    TUPLE_CENTER_URL = os.environ["TUPLE_CENTER_URL"]
    POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "5"))
    BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "10"))
    REID_WEIGHTS = os.environ.get("REID_WEIGHTS", "models/solider_swin_tiny_msmt17.pth")
    # Map the tracklet similarity to a belief weight: SCORE_SCALE * similarity + SCORE_BIAS
    SCORE_SCALE = float(os.environ.get("SCORE_SCALE", "1.0"))
    SCORE_BIAS = float(os.environ.get("SCORE_BIAS", "-0.8"))

    with (
        TupleCenterClient(url=TUPLE_CENTER_URL) as client,
        CameraPool() as cameras,
    ):
        scorer = Scorer(SoliderReID(weights=REID_WEIGHTS), SCORE_SCALE, SCORE_BIAS)
        matcher = Matcher(client, cameras, scorer, POLL_INTERVAL, BATCH_SIZE)
        matcher.run()
