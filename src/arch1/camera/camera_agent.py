"""Minimal camera behavior, independent of annotation labels and ML models."""

import logging

from arch1.camera.coordination import compare_tracks, consume_results, resolve_view
from arch1.models import CoordinationConfig, IdentityView, LocalTrack, TrackBelief
from arch1.tuple_center.workspace import TupleCentre

LOGGER = logging.getLogger(__name__)


class CameraAgent:
    """Assign frame-local observation IDs and publish to the shared workspace."""

    def __init__(self, camera_id: int, workspace: TupleCentre,
                 coordination: CoordinationConfig | None = None) -> None:
        self.coordination = coordination or CoordinationConfig()
        self.identity_view: IdentityView | None = None
        self.camera_id = camera_id
        self.workspace = workspace

    def receive_track(self, track: LocalTrack) -> None:
        """Publish a completed local track; embeddings come from a replaceable adapter."""
        if track.camera_id != self.camera_id:
            raise ValueError('A camera agent can only publish its own tracks')
        self.workspace.publish_track(track)

    def compare_tracks(self) -> tuple[TrackBelief, ...]:
        return compare_tracks(self.camera_id, self.workspace, self.coordination)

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
