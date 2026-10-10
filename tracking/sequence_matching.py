"""Real-evidence baseline for overlapping calibrated cameras; no GT access."""

from dataclasses import dataclass
from pathlib import Path
import statistics
import math

from agents.models import LocalTrack


@dataclass(frozen=True)
class TrajectoryGate:
    max_median_distance: float = 1.0
    max_p90_distance: float = 2.0
    min_shared_samples: int = 4

    def __post_init__(self):
        if (not all(math.isfinite(x) and x > 0 for x in (self.max_median_distance, self.max_p90_distance))
                or self.max_p90_distance < self.max_median_distance
                or type(self.min_shared_samples) is not int or self.min_shared_samples < 1):
            raise ValueError('Trajectory gate requires positive ordered distances and a positive sample count')

    def distances(self, first: LocalTrack, second: LocalTrack) -> list[float]:
        a = {s.timestamp:s.ground_xy for s in first.samples if s.ground_xy is not None}
        b = {s.timestamp:s.ground_xy for s in second.samples if s.ground_xy is not None}
        return [math.dist(a[t], b[t]) for t in sorted(a.keys() & b.keys())]

    def __call__(self, first: LocalTrack, second: LocalTrack) -> bool:
        distances = sorted(self.distances(first, second))
        if len(distances) < self.min_shared_samples:
            return False
        p90 = distances[math.ceil(.9*len(distances))-1]
        return statistics.median(distances) <= self.max_median_distance and p90 <= self.max_p90_distance


class SilhouetteSequenceScorer:
    """Compare synchronized individual silhouettes instead of pooled moments.

    This is a deterministic shape baseline, not a trained cross-encoder and not a
    guarantee of stronger identity evidence. Null means evidence is insufficient.
    """

    name = 'synchronized_silhouette_cosine_v1'

    def __init__(self, min_shared_masks: int = 4):
        self.min_shared_masks = min_shared_masks
        self.calls = 0
        self._cache = {}

    def _load(self, track):
        import numpy as np
        from reid.gait import frame_features
        if track.evidence_ref is None:
            return {}
        path = Path(track.evidence_ref)
        if path not in self._cache:
            with np.load(path, allow_pickle=False) as data:
                vectors = frame_features(data['masks'])
                self._cache[path] = dict(zip(map(float, data['timestamps']), vectors))
        return self._cache[path]

    def score(self, first: LocalTrack, second: LocalTrack) -> float | None:
        import numpy as np
        self.calls += 1
        a, b = self._load(first), self._load(second)
        times = sorted(a.keys() & b.keys())
        if len(times) < self.min_shared_masks:
            return None
        return float(np.clip(np.mean([np.dot(a[t], b[t]) for t in times]), 0, 1))
