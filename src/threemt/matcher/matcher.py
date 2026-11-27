"""Matcher agent entry point."""

import logging
import time
import httpx
import os

log = logging.getLogger(__name__)


class Matcher:
    """Matcher agent.

    The matcher asks the tuple center for the edges to review.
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

        # Interval before polling again when there is nothing left to review
        self.poll_interval = poll_interval
        # Edges to process before asking for the list again
        self.batch_size = batch_size

        # Shutdown condition
        self.done = False
        # Number of edges reviewed so far
        self.reviewed = 0
        # Cache tracklet embeddings
        self.embeddings = {}

    def step(self):
        """Review one batch of the most uncertain edges.

        When all cameras are done, stop and return number of unreviewed edges.
        """
        cameras_done = self.client.status()["cameras_done"]
        edges = self.client.review()

        if cameras_done:
            self.client.done("matcher")
            self.done = True
            log.info('Cameras are done: stopping after %d reviews, with %d edges unreviewed', self.reviewed, len(edges))
            return False

        selected = self.select_edges(edges)
        start = time.monotonic()
        for edge in selected:
            try:
                weight = self.process_edge(edge)
            except httpx.HTTPError as error:
                log.warning('Camera request failed for edge %s - %s: %s', edge["a"], edge["b"], error)
                continue
            self.client.add_belief("matcher", edge["a"], edge["b"], weight)
            self.reviewed += 1
        if selected:
            log.info('Reviewed %d of %d uncertain edges in %.2f s', len(selected), len(edges), time.monotonic() - start)

        return len(edges) > len(selected)

    def process_edge(self, edge):
        """Return the matcher's belief weight for the edge."""
        return self.scorer.score(self.embed(edge["a"]), self.embed(edge["b"]), edge["weight"])

    def embed(self, ref):
        """Return the crop embeddings.

        Pulling tracklet from its camera if first time reviewing.
        """
        key = (ref["camera_id"], ref["track_id"])
        if key not in self.embeddings:
            tracklet = self.cameras.get_tracklet(ref["camera_url"], ref["track_id"])
            if tracklet is None:
                log.warning('Camera does not know tracklet %s', ref)
            self.embeddings[key] = None if tracklet is None else self.scorer.embed(tracklet)
        return self.embeddings[key]

    def select_edges(self, edges):
        """Select the edges to process."""
        # Prototype: select edges closer to 0
        return sorted(edges, key=lambda edge: abs(edge["weight"]))[:self.batch_size]

    def run(self):
        """Review edges until the cameras are done, then idle until stopped."""
        while True:
            busy = False
            if not self.done:
                try:
                    busy = self.step()
                except httpx.HTTPError as error:
                    log.warning('Tuple center request failed: %s', error)
            # Poll again right away if edges are waiting
            if not busy:
                time.sleep(self.poll_interval)


if __name__ == "__main__":
    from threemt.camera.client import CameraPool
    from threemt.matcher.scorer import Scorer
    from threemt.matcher.solider import SoliderReID
    from threemt.tuple_center.calibration import Calibration
    from threemt.tuple_center.client import TupleCenterClient

    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"))
    # Disable httpx logs
    logging.getLogger("httpx").setLevel(logging.WARNING)

    TUPLE_CENTER_URL = os.environ["TUPLE_CENTER_URL"]
    POLL_INTERVAL = float(os.environ["POLL_INTERVAL"])
    BATCH_SIZE = int(os.environ["BATCH_SIZE"])
    REID_WEIGHTS = os.environ["REID_WEIGHTS"]
    CALIBRATION = os.environ["CALIBRATION"]

    with (
        TupleCenterClient(url=TUPLE_CENTER_URL) as client,
        CameraPool() as cameras,
    ):
        scorer = Scorer(SoliderReID(weights=REID_WEIGHTS), Calibration(CALIBRATION))
        matcher = Matcher(client, cameras, scorer, POLL_INTERVAL, BATCH_SIZE)
        matcher.run()
