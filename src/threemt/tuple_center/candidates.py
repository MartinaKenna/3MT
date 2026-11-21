"""Candidate index for the tuple ceneter.

When a new tracklet is logged, the tuple center retrieves other tracklets for preliminary
comparison. This module implements the index that allows efficient retrieval of these tracklets.

For now, it is implemented in python, but we might want to replace it with a specialized fast knn store.
For now, the store exists in RAM. We might want to make it persistent in the future.
We might also want to drop old tracks to preserver RAM.
"""

import logging
import numpy as np

# Set up logging
log = logging.getLogger(__name__)

class CandidateIndex:
    """Find earlier: tracklets that might share the same identity.

    Retrieves up to K previously concluded tracks within given window
    whose similarity is at least min_similarity.
    """

    def __init__(self, k, window, min_similarity, normalize=lambda x: x / np.linalg.norm(x)):
        """Contructor."""
        self.k = k
        self.window = window # In frames
        self.min_similarity = min_similarity
        self.normalize = normalize

        # Parallel lists
        self.keys = [] # SQLite keys
        self.ends = [] # End frame of the track
        self.vectors = [] # Global appearence vectors

    def add(self, key, end, vector):
        """Insert new tracklet."""
        self.keys.append(key)
        self.ends.append(end)
        self.vectors.append(self.normalize(vector))
        log.debug("add %s end=%s (size=%d)", key, end, len(self.keys))

    def search(self, start, vector):
        """Return up to k closest tracklets that ended before start and are similar enough."""

        # Filter by ending time: ended before start, within window
        ends = np.array(self.ends)
        idx = np.flatnonzero((ends < start) & (ends >= start - self.window))

        if len(idx) == 0:
            log.debug("search start=%s -> 0 candidates (size=%d)", start, len(self.keys))
            return []

        # Compute similarities
        query = self.normalize(vector)
        sims = np.stack([self.vectors[i] for i in idx]) @ query

        candidates = [(self.keys[i], float(s)) for i, s in zip(idx, sims) if s >= self.min_similarity]
        candidates.sort(key=lambda c: c[1], reverse=True)
        top_k = candidates[:self.k]

        log.debug("search start=%s -> %d/%d, best=%s", start, len(top_k), len(idx), top_k[0] if top_k else None)

        # Return candidates and similarities
        return top_k
