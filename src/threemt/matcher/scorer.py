"""Score pairs of tracklets."""

import logging

log = logging.getLogger(__name__)


class Scorer:
    """Score a pair of tracklets."""

    def __init__(self, reid, scale, bias):
        self.reid = reid
        self.scale = scale
        self.bias = bias

    def similarity(self, a, b):
        """Return the similarity of two tracklets, or None if either has no crops."""
        crops_a = [d["crop"] for d in a["detections"] if d["crop"] is not None]
        crops_b = [d["crop"] for d in b["detections"] if d["crop"] is not None]
        if not crops_a or not crops_b:
            return None

        sims = self.reid.embed(crops_a) @ self.reid.embed(crops_b).T
        return float((sims.max(axis=1).mean() + sims.max(axis=0).mean()) / 2)

    def score(self, a, b, prior):
        """Return the belief weight for the pair."""
        sim = self.similarity(a, b)
        if sim is None:
            log.warning('No crops to score tracklets %s and %s', a["track_id"], b["track_id"])
            return prior

        weight = self.scale * sim + self.bias
        return weight
