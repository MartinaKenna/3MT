"""Synchronized BEV tracklet evidence for the existing camera-agent pipeline.

This is a lightweight, deterministic association adapter inspired by multi-view
BEV tracking. It does not replace the agents, shared TupleCentre, Matcher, or
Observer, and it never reads WILDTRACK annotations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import statistics

import numpy as np

from agents.models import LocalTrack, canonical_pair


@dataclass(frozen=True)
class BEVAssociationConfig:
    minimum_shared_samples: int = 4
    geometry_sigma_m: float = 0.9
    maximum_median_distance_m: float = 2.5
    maximum_p90_distance_m: float = 5.0
    geometry_weight: float = 0.8
    appearance_weight: float = 0.2
    minimum_score: float = 0.45
    ambiguity_margin: float = 0.04

    def __post_init__(self):
        if type(self.minimum_shared_samples) is not int or self.minimum_shared_samples < 2:
            raise ValueError('minimum_shared_samples must be an integer >= 2')
        if not math.isfinite(self.geometry_sigma_m) or self.geometry_sigma_m <= 0:
            raise ValueError('geometry_sigma_m must be positive and finite')
        if (not math.isfinite(self.maximum_median_distance_m)
                or not math.isfinite(self.maximum_p90_distance_m)
                or self.maximum_median_distance_m <= 0
                or self.maximum_p90_distance_m < self.maximum_median_distance_m):
            raise ValueError('Geometry distance limits must be finite, positive, and ordered')
        weights = (self.geometry_weight, self.appearance_weight)
        if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError('Evidence weights must be finite, non-negative, and not both zero')
        if not 0 <= self.minimum_score <= 1 or not 0 <= self.ambiguity_margin <= 1:
            raise ValueError('Score and ambiguity thresholds must be in [0, 1]')


class SynchronizedBEVScorer:
    """Score tracklets using same-time ground-plane distance and OSNet evidence.

    Appearance vectors are optional; only the explicitly supplied frame-level
    evidence is used. Distance is the primary cue, with appearance as a modest
    tie-breaker. A candidate is withheld when a competing track is nearly as
    strong for either endpoint.
    """

    name = 'synchronized_bev_geometry_appearance_v1'

    def __init__(self, tracks: list[LocalTrack], evidence_path: Path | None = None,
                 config: BEVAssociationConfig | None = None):
        self.config = config or BEVAssociationConfig()
        self.calls = 0
        self.diagnostics: list[dict] = []
        self._frame_vectors: dict[tuple[int, int], dict[float, np.ndarray]] = {}
        if evidence_path is not None:
            import json
            for row in json.loads(evidence_path.read_text(encoding='utf-8')):
                key = tuple(map(int, row['key']))
                self._frame_vectors[key] = {
                    float(t): np.asarray(v, dtype=np.float32)
                    for t, v in zip(row['times'], row['vectors'], strict=True)
                }
        self._tracks = {track.key: track for track in tracks}
        self._table: dict[tuple, dict] = {}
        self._alternatives: dict[tuple, list[float]] = {}
        ordered = sorted(tracks, key=lambda t: t.key)
        for index, first in enumerate(ordered):
            for second in ordered[index + 1:]:
                if first.camera_id == second.camera_id:
                    continue
                a = {sample.timestamp: sample.ground_xy for sample in first.samples
                     if sample.ground_xy is not None}
                b = {sample.timestamp: sample.ground_xy for sample in second.samples
                     if sample.ground_xy is not None}
                times = sorted(a.keys() & b.keys())
                if len(times) < self.config.minimum_shared_samples:
                    continue
                distances = np.asarray([math.dist(a[t], b[t]) for t in times], dtype=float)
                median = float(np.median(distances))
                p90 = float(np.percentile(distances, 90))
                if (median > self.config.maximum_median_distance_m
                        or p90 > self.config.maximum_p90_distance_m):
                    continue
                geom = math.exp(-0.5 * (median / self.config.geometry_sigma_m) ** 2)
                geom *= math.exp(-max(0.0, p90 - 1.3) / 5.0)
                va, vb = self._frame_vectors.get(first.key, {}), self._frame_vectors.get(second.key, {})
                cosines = []
                for timestamp in times:
                    if timestamp in va and timestamp in vb:
                        x, y = va[timestamp], vb[timestamp]
                        denom = float(np.linalg.norm(x) * np.linalg.norm(y))
                        if denom > 1e-12:
                            cosines.append(float(np.dot(x, y) / denom))
                appearance = float(np.median(cosines)) if cosines else None
                app_score = None if appearance is None else min(1.0, max(0.0, (appearance - 0.5) / 0.4))
                if app_score is None:
                    score = geom
                else:
                    score = ((self.config.geometry_weight * geom
                              + self.config.appearance_weight * app_score)
                             / (self.config.geometry_weight + self.config.appearance_weight))
                pair = canonical_pair(first.key, second.key)
                self._table[pair] = {
                    'score': float(np.clip(score, 0.0, 1.0)),
                    'median_distance_m': median,
                    'p90_distance_m': p90,
                    'shared_samples': len(times),
                    'appearance_cosine': appearance,
                    'geometry_score': geom,
                }
        by_endpoint: dict[tuple, list[tuple]] = {}
        for pair, item in self._table.items():
            cameras = tuple(sorted((pair[0][0], pair[1][0])))
            for endpoint in pair:
                by_endpoint.setdefault((cameras, endpoint), []).append(pair)
        for pair, item in self._table.items():
            cameras = tuple(sorted((pair[0][0], pair[1][0])))
            others = set().union(*(set(by_endpoint.get((cameras, endpoint), ())) for endpoint in pair))
            others.discard(pair)
            self._alternatives[pair] = [self._table[other]['score'] for other in others]

    @property
    def diagnostics_summary(self) -> dict:
        return {'candidate_pairs': len(self._table), 'scored_requests': self.calls,
                'accepted_by_scorer': sum(not row.get('abstained', False)
                                          and row['score'] >= self.config.minimum_score
                                          for row in self.diagnostics)}

    def score(self, first: LocalTrack, second: LocalTrack) -> float | None:
        self.calls += 1
        pair = canonical_pair(first.key, second.key)
        item = self._table.get(pair)
        if item is None:
            self.diagnostics.append({'pair': pair, 'score': None,
                                     'reason': 'Insufficient shared BEV samples or outside distance limits'})
            return None
        alternatives = self._alternatives.get(pair, ())
        margin = item['score'] - max(alternatives) if alternatives else None
        ambiguous = margin is not None and margin < self.config.ambiguity_margin
        score = item['score'] if item['score'] >= self.config.minimum_score and not ambiguous else None
        self.diagnostics.append({'pair': pair, **item, 'margin': margin,
                                 'abstained': score is None,
                                 'reason': 'Ambiguous competing tracklet' if ambiguous else
                                           'Below association score threshold' if score is None else None})
        return score
