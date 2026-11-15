"""Matcher agent entry point."""


class Matcher:
    """Matcher agent.

    Pass a tuple center client at initialization time.
    """

    def __init__(self, client):
        self.client = client

    def run(self):
        """Check that the tuple center is reachable."""
        return self.client.health()


if __name__ == "__main__":
    import logging
    import os

    from threemt.tuple_center.client import TupleCenterClient

    # Attach a stderr handler to the root logger
    # We set it here because this file is the matcher entry point
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"))
    log = logging.getLogger(__name__)

    TUPLE_CENTER_URL = os.environ["TUPLE_CENTER_URL"]

    with TupleCenterClient(url=TUPLE_CENTER_URL) as client:
        matcher = Matcher(client)
        log.info('Tuple center health: %s', matcher.run())
