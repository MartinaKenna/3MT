"""Candidate index for the tuple ceneter.

When a new tracklet is logged, the tuple center retrieves other tracklets for preliminary
comparison. This module implements the index that allows efficient retrieval of these tracklets.

For now, it is implemented in python, but we might want to replace it with a specialized fast knn store.
For now, the store exists in RAM. We might want to make it persistent in the future.
We might also want to drop old tracks to preserver RAM.
"""

import numpy as np


class CandidateIndex:
    """Find earlier: tracklets that might share the same identity.

    Retrieves K previously concluded tracks within given window
    """

    def __init__(self, k, window, normalize=lambda x: x / np.linalg.norm(x)):
        """Contructor."""
        self.k = k
        self.window = window # In frames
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

    def search(self, start, vector):
        """Return k closest tracklets that ended before start."""

        if not self.keys:
            return []

        # Filter by ending time
        recent = np.array(self.ends) >= start - self.window
        idx = np.floatnonzero(recent)
        
        if len(idx) == 0:
            return [] 

        # Compute similarities
        query = self.normalize(vector)
        sims = np.stack([self.vectors[i] for i in idx]) @ query

        candidates = [(self.keys[i], float(s)) for i, s in zip(idx, sims)]
        candidates.sort(key=lambda c: c[1], reverse=True)
        top_k = candidates[:k]

        return top_k

