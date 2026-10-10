"""A single pull-based Matcher and its replaceable pair-scoring adapter."""

import logging
from typing import Protocol

from agents.models import (CameraFrame, GlobalTrackObservation, LocalTrack, MatchResult,
                          TrackPair, canonical_pair)
from agents.workspace import TupleCentre

LOGGER = logging.getLogger(__name__)


class PairScorer(Protocol):
    name: str

    def score(self, first: LocalTrack, second: LocalTrack) -> float | None: ...


class GlobalFrameBackend(Protocol):
    """Replaceable synchronized multi-view inference backend."""

    name: str
    camera_ids: tuple[int, ...]

    def infer(self, frame_id: str, frames: tuple[CameraFrame, ...]) -> tuple[GlobalTrackObservation, ...]: ...


class MockPairScorer:
    """Explicit synthetic scores. No reference labels or model quality claims."""

    name = 'configured_mock'

    def __init__(self, scores: dict[TrackPair, float] | None = None, default: float = 0.5) -> None:
        self.scores = dict(scores or {})
        self.default = default
        self.calls = 0
        MatchResult(((1, 1), (2, 1)), default, self.name)
        for pair, score in self.scores.items():
            if pair != canonical_pair(*pair):
                raise ValueError('Mock score keys must be canonical pairs')
            MatchResult(pair, score, self.name)

    def score(self, first: LocalTrack, second: LocalTrack) -> float:
        self.calls += 1
        return self.scores.get(canonical_pair(first.key, second.key), self.default)


class MatcherAgent:
    def __init__(self, workspace: TupleCentre, scorer: PairScorer | None = None) -> None:
        self.workspace, self.scorer = workspace, scorer

    def poll(self) -> tuple[MatchResult, ...]:
        results = []
        requests = self.workspace.inspect_requests(pending_only=True)
        if requests and self.scorer is None:
            raise RuntimeError('Track-pair requests exist but no PairScorer is configured')
        for request in requests:
            first, second = (self.workspace.get_track(key) for key in request.pair)
            score = self.scorer.score(first, second)
            result = MatchResult(request.pair, score, self.scorer.name,
                                 'Insufficient compatible evidence' if score is None else None)
            self.workspace.publish_result(result)
            results.append(result)
            LOGGER.info('Matcher: %s -> %s (%s)', request.request_id, result.score, result.scorer)
        return tuple(results)

    def process_multiview_frame(self, frame_id: str,
                                backend: GlobalFrameBackend) -> tuple[GlobalTrackObservation, ...]:
        """Fuse a complete synchronized camera bundle and publish one result."""
        frames = self.workspace.inspect_camera_frames(frame_id)
        camera_ids = tuple(sorted(frame.camera_id for frame in frames))
        if camera_ids != tuple(sorted(backend.camera_ids)):
            raise ValueError(f'Incomplete synchronized bundle for {frame_id}: {camera_ids}')
        observations = backend.infer(frame_id, frames)
        self.workspace.publish_global_frame(frame_id, observations)
        LOGGER.info('Matcher %s fused frame %s from %d cameras into %d global tracks',
                    backend.name, frame_id, len(frames), len(observations))
        return observations
