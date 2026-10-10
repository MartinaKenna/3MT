"""Minimal camera behavior, independent of annotation labels and ML models."""

import logging
from typing import Callable

from agents.coordination import compare_tracks, consume_results, resolve_view
from agents.models import (CameraFrame, CameraInput, CoordinationConfig, IdentityBelief, IdentityView,
                           LocalObservation, LocalTrack, MatchingConfig, TrackBelief,
                           cosine_similarity, unit_vector)
from agents.workspace import TupleCentre

LOGGER = logging.getLogger(__name__)


class CameraAgent:
    """Assign frame-local observation IDs and publish to the shared workspace."""

    def __init__(self, camera_id: int, workspace: TupleCentre, config: MatchingConfig | None = None,
                 coordination: CoordinationConfig | None = None,
                 pair_gate: Callable[[LocalTrack, LocalTrack], bool] | None = None,
                 similarity_scorer=None) -> None:
        self.config = config or MatchingConfig()
        self.coordination = coordination or CoordinationConfig()
        self.pair_gate = pair_gate
        self.similarity_scorer = similarity_scorer
        self.identity_view: IdentityView | None = None
        self._beliefs: dict[tuple, IdentityBelief] = {}
        self.camera_id = camera_id
        self.workspace = workspace
        self._frame_counts: dict[str, int] = {}

    def receive(self, detection: CameraInput) -> LocalObservation:
        if detection.camera_id != self.camera_id:
            raise ValueError("A camera agent can only receive its own camera's observations")
        embedding = None if detection.embedding is None else tuple(detection.embedding)
        if embedding is not None:
            unit_vector(embedding)  # Validate before publishing anything.
        local_id = self._frame_counts.get(detection.frame_id, 0) + 1
        observation = LocalObservation(detection.frame_id, self.camera_id, local_id, detection.bbox, embedding)
        self.workspace.publish(observation)
        self._frame_counts[detection.frame_id] = local_id
        LOGGER.debug("Camera %s published local observation %s", self.camera_id, local_id)
        return observation


    @property
    def beliefs(self) -> tuple[IdentityBelief, ...]:
        """This camera's local beliefs, also published as workspace artifacts."""
        return tuple(self._beliefs.values())

    def compare_observations(self) -> tuple[IdentityBelief, ...]:
        """Compare same-frame observations from other cameras; return new beliefs."""
        created = []
        observations = self.workspace.inspect()
        for own in self.workspace.inspect(self.camera_id):
            if own.embedding is None:
                continue
            for other in observations:
                if other.camera_id == self.camera_id or other.frame_id != own.frame_id or other.embedding is None:
                    continue
                pair = (own.key, other.key)
                if pair in self._beliefs:
                    continue
                score = cosine_similarity(own.embedding, other.embedding)
                accepted = score >= self.config.acceptance_threshold
                LOGGER.info("Camera %s: %s vs %s | similarity=%.4f | %s", self.camera_id,
                            own.key, other.key, score, "belief proposed" if accepted else "below threshold")
                if accepted:
                    belief = IdentityBelief(self.camera_id, own.key, other.key, score)
                    self.workspace.publish_belief(belief)
                    self._beliefs[pair] = belief
                    created.append(belief)
        return tuple(created)

    def receive_track(self, track: LocalTrack) -> None:
        """Publish a completed local track; embeddings come from a replaceable adapter."""
        if track.camera_id != self.camera_id:
            raise ValueError('A camera agent can only publish its own tracks')
        self.workspace.publish_track(track)

    def receive_frame(self, frame_id: str, image_path: str) -> CameraFrame:
        """Publish this camera's image reference for a synchronized BEV pass."""
        frame = CameraFrame(self.camera_id, frame_id, image_path)
        self.workspace.publish_camera_frame(frame)
        LOGGER.debug('Camera %s published image evidence for frame %s', self.camera_id, frame_id)
        return frame

    def compare_tracks(self) -> tuple[TrackBelief, ...]:
        return compare_tracks(self.camera_id, self.workspace, self.coordination,
                              self.pair_gate, self.similarity_scorer)

    @property
    def track_beliefs(self) -> tuple[TrackBelief, ...]:
        """Only beliefs authored by this camera, distinct from its shared evidence."""
        return tuple(b for b in self.workspace.inspect_track_beliefs() if b.author_camera_id == self.camera_id)

    def consume_matcher_results(self) -> tuple[TrackBelief, ...]:
        return consume_results(self.camera_id, self.workspace, self.coordination)

    def refresh_identity_view(self) -> IdentityView:
        self.identity_view = resolve_view(self.camera_id, self.workspace.inspect_tracks(),
                                          self.workspace.inspect_track_beliefs(), self.workspace.identity_revision)
        self.workspace.publish_identity_view(self.identity_view)
        return self.identity_view
