"""Data models for agent configuration, observations, and track artifacts."""
from dataclasses import dataclass
import math
from typing import Literal

def unit_vector(values: tuple[float, ...]) -> tuple[float, ...]:
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("An embedding must be non-empty and contain only finite values")
    # Scale first to avoid overflow for large finite input values.
    scale = max(abs(v) for v in values)
    if scale == 0:
        raise ValueError("An embedding must not be a zero vector")
    scaled = tuple(v / scale for v in values)
    norm = math.hypot(*scaled)
    return tuple(v / norm for v in scaled)


def cosine_similarity(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    if len(first) != len(second):
        raise ValueError("Embeddings must have the same dimension")
    a, b = unit_vector(first), unit_vector(second)
    score = math.fsum(x * y for x, y in zip(a, b))
    return max(-1.0, min(1.0, score))


@dataclass(frozen=True)
class CoordinationConfig:
    """Thresholds for completed-track coordination"""

    local_acceptance: float = 0.90
    review_threshold: float = 0.65
    matcher_acceptance: float = 0.80
    ambiguity_margin: float = 0.05
    max_time_gap: float = 2.0

    def __post_init__(self) -> None:
        values = (self.local_acceptance, self.review_threshold, self.matcher_acceptance,
                  self.ambiguity_margin, self.max_time_gap)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Coordination settings must be finite')
        if not -1 <= self.review_threshold <= self.local_acceptance <= 1:
            raise ValueError('Require -1 <= review threshold <= local acceptance <= 1')
        if not 0 <= self.matcher_acceptance <= 1 or not 0 <= self.ambiguity_margin <= 2 or self.max_time_gap < 0:
            raise ValueError('Invalid matcher threshold, ambiguity margin or time gap')


TrackKey = tuple[int, int]
TrackPair = tuple[TrackKey, TrackKey]


def canonical_pair(first: TrackKey, second: TrackKey) -> TrackPair:
    if first == second:
        raise ValueError('A match needs two different tracks')
    return tuple(sorted((first, second)))


def pair_id(pair: TrackPair) -> str:
    return '--'.join(f'C{camera:02d}-T{track:03d}' for camera, track in pair)


@dataclass(frozen=True)
class TrackSample:
    frame_id: str
    timestamp: float
    bbox: tuple[float, float, float, float]
    ground_xy: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not self.frame_id or not math.isfinite(self.timestamp):
            raise ValueError('A sample needs a frame ID and finite timestamp')
        box = tuple(self.bbox)
        if len(box) != 4 or not all(math.isfinite(v) for v in box):
            raise ValueError('A box must contain four finite coordinates')
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('A sample box must have positive area')
        object.__setattr__(self, 'bbox', box)
        if self.ground_xy is not None:
            point = tuple(self.ground_xy)
            if len(point) != 2 or not all(math.isfinite(v) for v in point):
                raise ValueError('Ground coordinates must contain two finite values')
            object.__setattr__(self, 'ground_xy', point)


@dataclass(frozen=True)
class LocalTrack:
    camera_id: int
    local_track_id: int
    start_time: float
    end_time: float
    embedding: tuple[float, ...] | None
    samples: tuple[TrackSample, ...] = ()
    evidence_ref: str | None = None
    embedding_kind: str = 'unspecified'

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 1 for v in (self.camera_id, self.local_track_id)):
            raise ValueError('Camera and local track IDs must be positive integers')
        if not all(math.isfinite(v) for v in (self.start_time, self.end_time)) or self.end_time < self.start_time:
            raise ValueError('Track interval must be finite and ordered')
        embedding = None if self.embedding is None else tuple(self.embedding)
        samples = tuple(self.samples)
        if embedding is not None:
            unit_vector(embedding)
        if not self.embedding_kind:
            raise ValueError('Embedding kind must be explicit')
        times = [sample.timestamp for sample in samples]
        if times != sorted(set(times)) or any(t < self.start_time or t > self.end_time for t in times):
            raise ValueError('Sample times must increase strictly inside the track interval')
        object.__setattr__(self, 'embedding', embedding)
        object.__setattr__(self, 'samples', samples)

    @property
    def key(self) -> TrackKey:
        return self.camera_id, self.local_track_id


@dataclass(frozen=True)
class TrackBelief:
    author_camera_id: int
    pair: TrackPair
    similarity: float
    state: Literal['pending', 'accepted', 'rejected', 'unresolved']
    source: Literal['local_cosine', 'matcher'] = 'local_cosine'
    matcher_score: float | None = None


@dataclass(frozen=True)
class MatchRequest:
    pair: TrackPair

    @property
    def request_id(self) -> str:
        return pair_id(self.pair)


@dataclass(frozen=True)
class MatchResult:
    pair: TrackPair
    score: float | None
    scorer: str
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.score is None and not self.reason:
            raise ValueError('An abstention requires a reason')
        if self.score is not None and (not math.isfinite(self.score) or not 0 <= self.score <= 1):
            raise ValueError('Matcher score must be finite and in [0, 1]')
        if not self.scorer:
            raise ValueError('Matcher results need scorer provenance')


@dataclass(frozen=True)
class IdentityGroup:
    identity_id: str
    members: tuple[TrackKey, ...]


@dataclass(frozen=True)
class IdentityConflict:
    pair: TrackPair
    reason: str


@dataclass(frozen=True)
class IdentityView:
    author_camera_id: int
    groups: tuple[IdentityGroup, ...]
    conflicts: tuple[IdentityConflict, ...]
    evidence_revision: int = 0
