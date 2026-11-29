"""Matcher agent entry point."""

import logging
import time
import httpx
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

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
        # Pull tracklets from the cameras in parallel
        self.pool = ThreadPoolExecutor(max_workers=16)

    def step(self):
        """Review one batch of the most uncertain edges.

        When all cameras are done and nothing is left to review,
        tell the tuple center that the matcher is done.
        """
        cameras_done = self.client.status()["cameras_done"]
        edges = self.client.review()

        if cameras_done and not edges:
            self.client.done("matcher")
            self.done = True
            log.info('Cameras are done and nothing is left to review: stopping after %d reviews', self.reviewed)
            return False

        selected = self.select_edges(edges)
        start = time.monotonic()
        self.embed_new(selected)
        # Post the whole batch at once: one request and one db transaction
        beliefs = []
        for edge in selected:
            a, b = edge["a"], edge["b"]
            embeddings_a = self.embeddings[(a["camera_id"], a["track_id"])]
            embeddings_b = self.embeddings[(b["camera_id"], b["track_id"])]
            beliefs.append((a, b, self.scorer.score(embeddings_a, embeddings_b, edge["weight"])))
        self.client.add_beliefs("matcher", beliefs)
        self.reviewed += len(selected)
        if selected:
            log.info('Reviewed %d of %d uncertain edges in %.2f s', len(selected), len(edges), time.monotonic() - start)

        return len(edges) > len(selected)

    def embed_new(self, edges):
        """Embed the tracklets of the edges that are not embedded yet.

        The tracklets are pulled from their cameras in parallel.
        """
        new = defaultdict(dict)
        for edge in edges:
            for ref in (edge["a"], edge["b"]):
                if (ref["camera_id"], ref["track_id"]) not in self.embeddings:
                    new[ref["camera_url"]][(ref["camera_id"], ref["track_id"])] = ref["track_id"]
        for tracklets in self.pool.map(self.pull, new.items()):
            for tracklet_key, tracklet in tracklets.items():
                if tracklet is None:
                    log.warning('Camera does not know tracklet %s', tracklet_key)
                self.embeddings[tracklet_key] = None if tracklet is None else self.scorer.embed(tracklet)

    def pull(self, camera):
        """Pull tracklets from one camera, given as (url, {key: track_id})."""
        url, track_ids = camera
        return {tracklet_key: self.cameras.get_tracklet(url, track_id) for tracklet_key, track_id in track_ids.items()}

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
