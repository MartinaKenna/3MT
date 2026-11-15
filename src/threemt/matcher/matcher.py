"""Matcher agent entry point."""

import logging
import time
import httpx

log = logging.getLogger(__name__)


class Matcher:
    """Matcher agent.

    The matcher periodically asks the tuple center for the edges to review.
    """

    def __init__(self, client, poll_interval):
        self.client = client # Tuple center client
        self.poll_interval = poll_interval
        self.num_edges = None # Number of edges at the last poll

    def step(self):
        """Ask the tuple center for the edges to review.

        Logs the number of edges only when it changes.
        """
        edges = self.client.review()
        if len(edges) != self.num_edges:
            log.info('%d edges to review', len(edges))
            self.num_edges = len(edges)
        # Prototype: confirm every belief
        for edge in edges:
            self.client.add_belief("matcher", edge["a"], edge["b"], edge["weight"])
        return edges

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

    with TupleCenterClient(url=TUPLE_CENTER_URL) as client:
        matcher = Matcher(client, POLL_INTERVAL)
        matcher.run()
