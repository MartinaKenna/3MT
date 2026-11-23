"""Score pairs of tracklets."""

import logging

log = logging.getLogger(__name__)


def embedding_similarity(embeddings_a, embeddings_b):
    """Return the similarity of two tracklets from the embeddings of their crops.

    Each crop is matched to its most similar crop of the other tracklet, both ways.
    """
    sims = embeddings_a @ embeddings_b.T
    return float((sims.max(axis=1).mean() + sims.max(axis=0).mean()) / 2)


class Scorer:
    """Score a pair of tracklets."""

    def __init__(self, reid, calibration):
        self.reid = reid
        self.calibration = calibration

    def embed(self, tracklet):
        """Return the embeddings of a tracklet's crops, or None if it has no crops."""
        crops = [d["crop"] for d in tracklet["detections"] if d["crop"] is not None]
        return self.reid.embed(crops) if crops else None

    def similarity(self, a, b):
        """Return the similarity of two tracklets, or None if either has no crops."""
        embeddings_a, embeddings_b = self.embed(a), self.embed(b)
        if embeddings_a is None or embeddings_b is None:
            return None
        return embedding_similarity(embeddings_a, embeddings_b)

    def score(self, a, b, prior):
        """Return the belief weight for the pair."""
        sim = self.similarity(a, b)
        if sim is None:
            log.warning('No crops to score tracklets %s and %s', a["track_id"], b["track_id"])
            return prior

        return self.calibration.weight(sim)
