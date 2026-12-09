"""Cross-camera appearance evidence with synchronized support and ambiguity abstention."""
from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tracking.sequence_matching import TrajectoryGate
from agents.models import canonical_pair


@dataclass(frozen=True)
class GlobalAppearanceConfig:
    minimum_samples: int = 4
    minimum_shared: int = 4
    minimum_margin: float = .05
    acceptance: float = .8
    percentile: float = 50.

    def __post_init__(self):
        if any(type(n) is not int or n < 2 for n in (self.minimum_samples, self.minimum_shared)):
            raise ValueError('Appearance evidence requires at least two samples')
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (self.minimum_margin, self.acceptance)):
            raise ValueError('Appearance thresholds must be finite and in [0, 1]')
        if not math.isfinite(self.percentile) or not 0 <= self.percentile <= 100:
            raise ValueError('Appearance percentile must be in [0, 100]')


def extract(tracks, rows, encoder, config):
    """Keep frame features separate from the original gait track artifacts."""
    evidence = {t.key: {} for t in tracks}
    samples = {}
    for track in tracks:
        for sample in track.samples:
            samples.setdefault((track.camera_id, sample.frame_id), []).append((track.key, sample))
    for row in rows:
        path = Path(row['image'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['image_sha256']:
            raise ValueError('Source image differs from saved tracking input')
        entries = samples.get((row['camera'], row['frame']), [])
        vectors = encoder.encode(path, [SimpleNamespace(bbox=s.bbox) for _, s in entries])
        for (key, sample), vector in zip(entries, vectors, strict=True):
            evidence[key][sample.timestamp] = vector
    return pool_tracks(tracks, evidence, config), evidence


def _center(vector, bias):
    if bias is None:
        return vector
    centered = np.asarray(vector) - bias
    norm = np.linalg.norm(centered)
    return centered / norm if norm > 0 else centered


def compute_global_appearance_camera_bias(evidence, mode='raw'):
    """Unsupervised per-camera bias for `GlobalAppearanceScorer`, pooled from every
    per-timestamp evidence vector (camera ID only, never a person identity label --
    same discipline as appearance_scoring.compute_camera_bias). `mode` selects the
    correction: 'raw' (no correction, returns None), 'global' (single pooled mean
    applied to every camera), 'percam' (per-camera mean, the D07/Woo-et-al.-style
    correction), or 'shrink' (empirical-Bayes blend of per-camera and global means,
    weighted by each camera's sample count and a data-derived k = within/between-camera
    variance ratio; see docs/research_log.md D25-D32 for the extensive validation and
    non-replication history behind this option -- treat 'shrink' as experimental."""
    if mode == 'raw':
        return None
    by_camera = {}
    for key, values in evidence.items():
        camera = key[0]
        for vector in values.values():
            by_camera.setdefault(camera, []).append(vector)
    by_camera = {c: np.array(v) for c, v in by_camera.items() if v}
    if len(by_camera) < 2:
        return None
    global_mean = np.mean(np.concatenate(list(by_camera.values())), axis=0)
    if mode == 'global':
        return {c: global_mean for c in by_camera}
    cam_mean = {c: v.mean(axis=0) for c, v in by_camera.items()}
    if mode == 'percam':
        return cam_mean
    if mode == 'shrink':
        sigma2 = np.mean([np.mean(np.sum((v - cam_mean[c]) ** 2, axis=1)) / v.shape[1] for c, v in by_camera.items()])
        between = np.stack([cam_mean[c] - global_mean for c in by_camera])
        tau2 = np.mean(np.sum(between ** 2, axis=1)) / between.shape[1]
        k = max(sigma2 / tau2, 1e-6)
        return {c: (n := len(by_camera[c])) / (n + k) * cam_mean[c] + (1 - n / (n + k)) * global_mean for c in by_camera}
    raise ValueError(f'Unknown camera_bias mode: {mode!r}')


def pool_tracks(tracks, evidence, config):
    enriched = []
    for track in tracks:
        vectors = list(evidence[track.key].values())
        embedding = None
        if len(vectors) >= config.minimum_samples:
            mean = np.mean(vectors, axis=0)
            norm = np.linalg.norm(mean)
            if norm > 0:
                embedding = tuple(map(float, mean/norm))
        enriched.append(replace(track, embedding=embedding,
                               embedding_kind='osnet_msmt17_mean_v1' if embedding else 'unavailable'))
    return enriched


class GlobalAppearanceScorer:
    """Median synchronized appearance cosine; competing matches cause abstention.

    Alternatives must overlap the pair's actual shared time, so sequential track
    fragments need not compete. Scores are similarities, not probabilities.
    """
    name = 'osnet_synchronized_geometry_margin_v1'

    def __init__(self, tracks, evidence, gate: TrajectoryGate, config: GlobalAppearanceConfig,
                 camera_bias: dict | None = None):
        """`camera_bias`, if given, maps camera_id to a bias vector subtracted from every
        per-timestamp evidence vector of that camera before scoring, with renormalization
        (see docs/research_log.md D28-D32 for the underlying camera-bias-correction
        investigation). Default None reproduces the original, uncorrected behavior exactly."""
        self.calls = 0
        self.config = config
        self.table = {}
        self.diagnostics = []
        for i, a in enumerate(tracks):
            for b in tracks[i+1:]:
                if a.camera_id == b.camera_id or a.embedding is None or b.embedding is None or not gate(a, b):
                    continue
                times = sorted(evidence[a.key].keys() & evidence[b.key].keys())
                if len(times) < config.minimum_shared:
                    continue
                if camera_bias is None:
                    scores = [float(np.dot(evidence[a.key][t], evidence[b.key][t])) for t in times]
                else:
                    va, vb = camera_bias.get(a.camera_id), camera_bias.get(b.camera_id)
                    scores = [float(np.dot(_center(evidence[a.key][t], va), _center(evidence[b.key][t], vb))) for t in times]
                self.table[canonical_pair(a.key, b.key)] = dict(score=float(np.clip(np.percentile(scores,config.percentile), 0, 1)),
                    shared_times=times, shared_samples=len(times), frame_cosines=scores)
        # Index only pairs that can compete with each other. This preserves the
        # original ambiguity rule while avoiding a full-table scan per request.
        self._alternatives = {}
        by_endpoint = {}
        for pair in self.table:
            cameras = tuple(sorted((pair[0][0], pair[1][0])))
            for endpoint in pair:
                by_endpoint.setdefault((cameras, endpoint), set()).add(pair)
        for pair, entry in self.table.items():
            cameras = tuple(sorted((pair[0][0], pair[1][0])))
            neighbors = set().union(*(by_endpoint[(cameras, endpoint)] for endpoint in pair))
            neighbors.discard(pair)
            self._alternatives[pair] = [
                self.table[other] for other in neighbors
                if set(self.table[other]['shared_times']) & set(entry['shared_times'])
            ]

    def score(self, first, second):
        self.calls += 1
        pair = canonical_pair(first.key, second.key)
        entry = self.table.get(pair)
        if entry is None:
            self.diagnostics.append(dict(pair=pair, score=None, reason='Insufficient compatible appearance evidence'))
            return None
        alternatives = [other['score'] for other in self._alternatives.get(pair, ())]
        margin = entry['score'] - max(alternatives) if alternatives else None
        ambiguous = margin is not None and margin < self.config.minimum_margin
        self.diagnostics.append(dict(pair=pair, **entry, margin=margin, abstained=ambiguous))
        return None if ambiguous else entry['score']
