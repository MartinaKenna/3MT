"""Score pairs of tracklets."""

import logging

log = logging.getLogger(__name__)


class Scorer:
    """Score a pair of tracklets."""

    def score(self, a, b, prior):
        """Return the belief weight for the pair."""
        # Prototype: confirm the belief of the center
        return prior
