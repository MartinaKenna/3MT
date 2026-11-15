"""Matcher agent entry point."""

import logging
import time
import httpx

log = logging.getLogger(__name__)


class Matcher:
    """Matcher agent.

    The matcher periodically asks the tuple center for the edges to review.
    """

    def __init__(self, client, poll_interval, batch_size):
        # Tuple center client
        self.client = client

        self.poll_interval = poll_interval

        # Edges to process before asking for the list again
        self.batch_size = batch_size

    def step(self):
        """Get review list and review batch."""
        edges = self.client.review()
        log.info('%d edges to review', len(edges))

        selected = self.select_edges(edges)
        log.info('%d edges to process', len(selected))

        for edge in selected:
            weight = self.process_edge(edge)
            self.client.add_belief("matcher", edge["a"], edge["b"], weight)

        return edges

    def process_edge(self, edge):
        """Return the matcher's belief weight for the edge."""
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


if __name__ == "__main__":
    import os

    from threemt.tuple_center.client import TupleCenterClient

    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"))
    # Disable httpx logs
    logging.getLogger("httpx").setLevel(logging.WARNING)

    TUPLE_CENTER_URL = os.environ["TUPLE_CENTER_URL"]
    POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "5"))
    BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "10"))

    with TupleCenterClient(url=TUPLE_CENTER_URL) as client:
        matcher = Matcher(client, POLL_INTERVAL, BATCH_SIZE)
        matcher.run()
