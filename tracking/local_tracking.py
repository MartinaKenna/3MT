"""Optional BoT-SORT/ByteTrack adapters. Never imports or receives dataset identity labels."""

from dataclasses import dataclass
import math
from types import SimpleNamespace

from detection.detector import Detection
from agents.models import LocalTrack, TrackSample


@dataclass(frozen=True)
class TrackingConfig:
    high_threshold: float = .25
    low_threshold: float = .1
    new_track_threshold: float = .25
    lost_buffer_frames: int = 4
    match_threshold: float = .8
    appearance_threshold: float = .8
    proximity_threshold: float = .5
    minimum_appearance_similarity: float | None = None
    require_recent_appearance: bool = False
    appearance_gallery_size: int = 0
    motion_gate_pixels: float | None = None
    appearance_cost_weight: float = 0.0

    def __post_init__(self):
        if type(self.require_recent_appearance) is not bool:
            raise ValueError('Recent appearance setting must be boolean')
        if type(self.appearance_gallery_size) is not int or self.appearance_gallery_size < 0:
            raise ValueError('Appearance gallery size must be a nonnegative integer')
        if self.minimum_appearance_similarity is not None and not (math.isfinite(self.minimum_appearance_similarity) and 0 <= self.minimum_appearance_similarity <= 1):
            raise ValueError('Minimum appearance similarity must be in [0, 1]')
        if self.motion_gate_pixels is not None and (not math.isfinite(self.motion_gate_pixels) or self.motion_gate_pixels <= 0):
            raise ValueError('Motion gate must be positive when configured')
        if not math.isfinite(self.appearance_cost_weight) or not 0 <= self.appearance_cost_weight <= 1:
            raise ValueError('Appearance cost weight must be in [0, 1]')
        values = (self.high_threshold, self.low_threshold, self.new_track_threshold, self.match_threshold,
                  self.appearance_threshold, self.proximity_threshold)
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError('Tracker thresholds must be finite and in [0, 1]')
        if (self.low_threshold > self.high_threshold or type(self.lost_buffer_frames) is not int
                or self.lost_buffer_frames < 1):
            raise ValueError('Tracker thresholds must be ordered and the buffer positive')


@dataclass(frozen=True)
class TrackedBox:
    local_track_id: int
    detection_id: int
    bbox: tuple[float, float, float, float]
    confidence: float


class BoTSortAdapter:
    """One instance per camera; returns confirmed observed boxes, not ghost boxes.

    Ultralytics' IDs use a process-wide counter. Preserve it around construction
    (the library resets it) and map backend IDs to camera-local public IDs. This
    adapter is intentionally sequential, like the current TupleCentre.
    """

    def __init__(self, camera_id: int, config: TrackingConfig | None = None, use_appearance: bool = False):
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.basetrack import BaseTrack
        self.camera_id, self.config = camera_id, config or TrackingConfig()
        if type(camera_id) is not int or camera_id < 1:
            raise ValueError('Camera ID must be a positive integer')
        args = SimpleNamespace(track_high_thresh=self.config.high_threshold,
            track_low_thresh=self.config.low_threshold, new_track_thresh=self.config.new_track_threshold,
            track_buffer=self.config.lost_buffer_frames, match_thresh=self.config.match_threshold,
            fuse_score=True, gmc_method='none', proximity_thresh=self.config.proximity_threshold,
            appearance_thresh=self.config.appearance_threshold, with_reid=False, model='auto')
        previous_count = BaseTrack._count
        if self.config.minimum_appearance_similarity is not None:
            if not use_appearance:
                raise ValueError('Appearance veto requires a person appearance encoder')
            from reid.appearance_tracking import ConservativeBoTSORT
            self.backend = ConservativeBoTSORT(args, self.config.minimum_appearance_similarity,
                                                self.config.require_recent_appearance,
                                                self.config.appearance_gallery_size, 25., self.config.motion_gate_pixels,
                                                self.config.appearance_cost_weight)
        else:
            self.backend = BOTSORT(args)
        BaseTrack._count = previous_count
        self.use_appearance = use_appearance
        if use_appearance:
            # Features are computed once by our verified person encoder and sliced
            # by Ultralytics before init_track; no detector-feature auto encoding.
            self.backend.args.with_reid = True
            self.backend.encoder = lambda embeddings, boxes: embeddings
        self._ids: dict[int, int] = {}
        self._samples: dict[int, list[TrackSample]] = {}
        self._last_time: float | None = None
        self._frames: set[str] = set()

    def update(self, frame_id: str, timestamp: float, detections: list[Detection],
               width: int = 1920, height: int = 1080, features=None) -> tuple[TrackedBox, ...]:
        import numpy as np
        from ultralytics.engine.results import Boxes
        if (not math.isfinite(timestamp) or (self._last_time is not None and timestamp <= self._last_time)
                or frame_id in self._frames or width < 1 or height < 1):
            raise ValueError('Frames must be unique with increasing timestamps and valid image dimensions')
        if len({d.detection_id for d in detections}) != len(detections):
            raise ValueError('Detection IDs must be unique within a frame')
        for detection in detections:
            TrackSample(frame_id, timestamp, detection.bbox)
            if not math.isfinite(detection.confidence) or not 0 <= detection.confidence <= 1:
                raise ValueError('Detection confidence must be finite and in [0, 1]')
        if self.use_appearance:
            if (features is None or features.ndim != 2 or len(features) != len(detections)
                    or not np.isfinite(features).all() or np.any(np.linalg.norm(features,axis=1) <= 0)):
                raise ValueError('Appearance tracking requires one finite nonzero feature per detection')
        elif features is not None:
            raise ValueError('Appearance features supplied to a motion-only tracker')
        values = np.array([[*d.bbox, d.confidence, 0] for d in detections], dtype=np.float32).reshape(-1, 6)
        output = self.backend.update(Boxes(values, (height, width)), feats=features)
        records = []
        for item in output:
            backend_id, index = int(item[4]), int(item[-1])
            if not 0 <= index < len(detections):
                raise RuntimeError('Unsupported BoT-SORT output: invalid detection index')
            local_id = self._ids.setdefault(backend_id, len(self._ids)+1)
            detection = detections[index]
            sample = TrackSample(frame_id, timestamp, detection.bbox)
            self._samples.setdefault(local_id, []).append(sample)
            records.append(TrackedBox(local_id, detection.detection_id, detection.bbox, detection.confidence))
        self._last_time = timestamp
        self._frames.add(frame_id)
        return tuple(sorted(records, key=lambda row: row.local_track_id))

    def completed_tracks(self) -> tuple[LocalTrack, ...]:
        """Take an end-of-clip snapshot. Missing embeddings stay missing."""
        return tuple(LocalTrack(self.camera_id, key, samples[0].timestamp, samples[-1].timestamp,
                                None, tuple(samples), embedding_kind='unavailable')
                     for key, samples in sorted(self._samples.items()))


class ByteTrackAdapter:
    """Same per-camera contract as BoTSortAdapter, backed by ultralytics' plain BYTETracker
    (motion+IoU association only -- no camera motion compensation, no appearance/ReID gating:
    ultralytics' BYTETracker has no `feats`-aware distance stage, unlike BOTSORT). Kept as a
    separate class rather than a flag on BoTSortAdapter so neither adapter silently accepts a
    config field the backend cannot act on.
    """

    def __init__(self, camera_id: int, config: TrackingConfig | None = None, use_appearance: bool = False):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.trackers.basetrack import BaseTrack
        if use_appearance or (config or TrackingConfig()).minimum_appearance_similarity is not None:
            raise ValueError('ByteTrack has no appearance/ReID stage; use BoTSortAdapter for appearance tracking')
        self.camera_id, self.config = camera_id, config or TrackingConfig()
        if type(camera_id) is not int or camera_id < 1:
            raise ValueError('Camera ID must be a positive integer')
        args = SimpleNamespace(track_high_thresh=self.config.high_threshold,
            track_low_thresh=self.config.low_threshold, new_track_thresh=self.config.new_track_threshold,
            track_buffer=self.config.lost_buffer_frames, match_thresh=self.config.match_threshold, fuse_score=True)
        previous_count = BaseTrack._count
        self.backend = BYTETracker(args)
        BaseTrack._count = previous_count
        self.use_appearance = False
        self._ids: dict[int, int] = {}
        self._samples: dict[int, list[TrackSample]] = {}
        self._last_time: float | None = None
        self._frames: set[str] = set()

    def update(self, frame_id: str, timestamp: float, detections: list[Detection],
               width: int = 1920, height: int = 1080, features=None) -> tuple[TrackedBox, ...]:
        import numpy as np
        from ultralytics.engine.results import Boxes
        if (not math.isfinite(timestamp) or (self._last_time is not None and timestamp <= self._last_time)
                or frame_id in self._frames or width < 1 or height < 1):
            raise ValueError('Frames must be unique with increasing timestamps and valid image dimensions')
        if len({d.detection_id for d in detections}) != len(detections):
            raise ValueError('Detection IDs must be unique within a frame')
        if features is not None:
            raise ValueError('ByteTrack has no appearance/ReID stage; do not pass features')
        for detection in detections:
            TrackSample(frame_id, timestamp, detection.bbox)
            if not math.isfinite(detection.confidence) or not 0 <= detection.confidence <= 1:
                raise ValueError('Detection confidence must be finite and in [0, 1]')
        values = np.array([[*d.bbox, d.confidence, 0] for d in detections], dtype=np.float32).reshape(-1, 6)
        output = self.backend.update(Boxes(values, (height, width)))
        records = []
        for item in output:
            backend_id, index = int(item[4]), int(item[-1])
            if not 0 <= index < len(detections):
                raise RuntimeError('Unsupported ByteTrack output: invalid detection index')
            local_id = self._ids.setdefault(backend_id, len(self._ids)+1)
            detection = detections[index]
            sample = TrackSample(frame_id, timestamp, detection.bbox)
            self._samples.setdefault(local_id, []).append(sample)
            records.append(TrackedBox(local_id, detection.detection_id, detection.bbox, detection.confidence))
        self._last_time = timestamp
        self._frames.add(frame_id)
        return tuple(sorted(records, key=lambda row: row.local_track_id))

    def completed_tracks(self) -> tuple[LocalTrack, ...]:
        """Take an end-of-clip snapshot. Missing embeddings stay missing."""
        return tuple(LocalTrack(self.camera_id, key, samples[0].timestamp, samples[-1].timestamp,
                                None, tuple(samples), embedding_kind='unavailable')
                     for key, samples in sorted(self._samples.items()))


TRACKER_BACKENDS = {'botsort': BoTSortAdapter, 'bytetrack': ByteTrackAdapter}


def build_adapter(backend: str, camera_id: int, config: TrackingConfig | None = None, use_appearance: bool = False):
    if backend not in TRACKER_BACKENDS:
        raise ValueError(f'Unknown tracker backend {backend!r}, choose one of {sorted(TRACKER_BACKENDS)}')
    return TRACKER_BACKENDS[backend](camera_id, config, use_appearance=use_appearance)
