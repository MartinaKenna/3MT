"""Data model for the agent architecture: configuration, observations, and track artifacts.
Merged from the former config/models/similarity/track_models modules -- all pure data classes
and math helpers, no behavior beyond validation, so they belong in one file together.
"""

from dataclasses import dataclass
import math
from typing import Literal


# --- numerical helpers -------------------------------------------------------------------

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


# --- configuration -------------------------------------------------------------------------

@dataclass(frozen=True)
class MatchingConfig:
    acceptance_threshold: float = 0.9

    def __post_init__(self) -> None:
        if not math.isfinite(self.acceptance_threshold) or not -1 <= self.acceptance_threshold <= 1:
            raise ValueError("The acceptance threshold must be finite and between -1 and 1")


@dataclass(frozen=True)
class CoordinationConfig:
    """Thresholds for completed-track coordination, separate from the old demo."""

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


# --- frame-local observations (pre-tracking) ----------------------------------------------

@dataclass(frozen=True)
class Observation:
    frame_id: str
    person_id: int  # Ground truth, not a model prediction.
    camera_id: int  # Human-readable camera numbering: 1 to 7.
    bbox: tuple[int, int, int, int]  # xmin, ymin, xmax, ymax; original coordinates.

    def intersects_image(self, width: int, height: int) -> bool:
        x1, y1, x2, y2 = self.bbox
        return max(0, x1) < min(width, x2) and max(0, y1) < min(height, y2)


@dataclass(frozen=True)
class CameraInput:
    """One frame-local detection, stripped of dataset identity labels."""

    frame_id: str
    camera_id: int
    bbox: tuple[float, float, float, float]
    embedding: tuple[float, ...] | None = None


@dataclass(frozen=True)
class LocalObservation:
    """A camera's observation; its local ID is not a global identity or track."""

    frame_id: str
    camera_id: int
    local_observation_id: int
    bbox: tuple[float, float, float, float]
    embedding: tuple[float, ...] | None = None

    @property
    def key(self) -> tuple[int, str, int]:
        return self.camera_id, self.frame_id, self.local_observation_id


@dataclass(frozen=True)
class IdentityBelief:
    """A camera's proposed association, not a resolved global identity."""

    author_camera_id: int
    own_observation: tuple[int, str, int]
    other_observation: tuple[int, str, int]
    similarity: float


# --- run-scoped track artifacts (post-tracking); reference identities are deliberately absent ---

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
    source: Literal['local_cosine', 'matcher', 'bev_scorer'] = 'local_cosine'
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


@dataclass(frozen=True)
class CameraFrame:
    """One camera's image reference for a synchronized multiview instant."""

    camera_id: int
    frame_id: str
    image_path: str

    def __post_init__(self) -> None:
        if type(self.camera_id) is not int or self.camera_id < 1:
            raise ValueError('Camera ID must be a positive integer')
        if not self.frame_id or not self.image_path:
            raise ValueError('Camera frames need a frame ID and image path')

    @property
    def key(self) -> tuple[str, int]:
        return self.frame_id, self.camera_id


@dataclass(frozen=True)
class GlobalTrackObservation:
    """A Matcher-produced ground-plane observation, with position in metres."""

    frame_id: str
    global_track_id: int
    x_m: float
    y_m: float
    confidence: float

    def __post_init__(self) -> None:
        if not self.frame_id or type(self.global_track_id) is not int or self.global_track_id < 1:
            raise ValueError('Global track observations need a frame ID and positive global ID')
        if not all(math.isfinite(v) for v in (self.x_m, self.y_m, self.confidence)):
            raise ValueError('Global track values must be finite')
        if not 0 <= self.confidence <= 1:
            raise ValueError('Confidence must be in [0, 1]')
