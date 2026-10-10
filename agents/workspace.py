"""A small shared in-memory workspace for a sequential, single-process demo."""

import logging
import math

from agents.models import (CameraFrame, GlobalTrackObservation, IdentityBelief, IdentityView, LocalObservation,
                           LocalTrack, MatchRequest, MatchResult, TrackBelief, TrackKey, TrackPair, canonical_pair)

LOGGER = logging.getLogger(__name__)


class TupleCentre:
    """Store immutable observations without assigning global identities."""

    def __init__(self) -> None:
        self._beliefs: dict[tuple, IdentityBelief] = {}
        self._observations: dict[tuple[int, str, int], LocalObservation] = {}
        self._tracks: dict[TrackKey, LocalTrack] = {}
        self._track_beliefs: dict[tuple[int, TrackPair], TrackBelief] = {}
        self._requests: dict[TrackPair, MatchRequest] = {}
        self._results: dict[TrackPair, MatchResult] = {}
        self._views: dict[int, IdentityView] = {}
        self._camera_frames: dict[tuple[str, int], CameraFrame] = {}
        self._global_frames: dict[str, tuple[GlobalTrackObservation, ...]] = {}
        self._revision = 0
        self._identity_revision = 0

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def identity_revision(self) -> int:
        """Changes only when the inputs to identity projection change."""
        return self._identity_revision

    def publish(self, observation: LocalObservation) -> None:
        if observation.key in self._observations:
            raise ValueError(f"Observation already published: {observation.key}")
        self._observations[observation.key] = observation
        self._revision += 1
        LOGGER.debug("Published observation %s", observation.key)

    def inspect(self, camera_id: int | None = None) -> tuple[LocalObservation, ...]:
        """Return a snapshot, optionally restricted to one camera."""
        return tuple(o for o in self._observations.values()
                     if camera_id is None or o.camera_id == camera_id)


    def publish_belief(self, belief: IdentityBelief) -> None:
        """Store a camera-authored belief; repeated identical publication is harmless."""
        if belief.own_observation not in self._observations or belief.other_observation not in self._observations:
            raise ValueError("Both observations must be published before a belief")
        if belief.author_camera_id != belief.own_observation[0] or belief.author_camera_id == belief.other_observation[0]:
            raise ValueError("A belief must link the author's camera to another camera")
        key = (belief.author_camera_id, belief.own_observation, belief.other_observation)
        if key in self._beliefs and self._beliefs[key] != belief:
            raise ValueError("Updating existing beliefs is not supported in this increment")
        if key not in self._beliefs:
            self._beliefs[key] = belief
            self._revision += 1

    def inspect_beliefs(self) -> tuple[IdentityBelief, ...]:
        return tuple(self._beliefs.values())

    def publish_track(self, track: LocalTrack) -> None:
        previous = self._tracks.get(track.key)
        if previous is not None and previous != track:
            raise ValueError('Completed tracks are immutable; use a new local track ID')
        if previous is None:
            self._tracks[track.key] = track
            self._revision += 1
            self._identity_revision += 1

    def inspect_tracks(self, camera_id: int | None = None) -> tuple[LocalTrack, ...]:
        return tuple(t for _, t in sorted(self._tracks.items())
                     if camera_id is None or t.camera_id == camera_id)

    def get_track(self, key: TrackKey) -> LocalTrack:
        return self._tracks[key]

    def _validate_pair(self, pair: TrackPair) -> None:
        if len(pair) != 2 or pair != canonical_pair(*pair):
            raise ValueError('Pairs must be canonical')
        if any(key not in self._tracks for key in pair):
            raise ValueError('Both tracks must be published first')
        if pair[0][0] == pair[1][0]:
            raise ValueError('Matching requests and beliefs must cross cameras')

    def publish_track_belief(self, belief: TrackBelief) -> None:
        self._validate_pair(belief.pair)
        if belief.author_camera_id not in (belief.pair[0][0], belief.pair[1][0]):
            raise ValueError('Belief author must own one of the tracks')
        if not math.isfinite(belief.similarity) or not -1 <= belief.similarity <= 1:
            raise ValueError('Similarity must be finite and in [-1, 1]')
        if belief.state not in ('pending', 'accepted', 'rejected', 'unresolved'):
            raise ValueError('Unknown belief state')
        if belief.source == 'matcher':
            result = self._results.get(belief.pair)
            if result is None or result.score != belief.matcher_score or belief.state == 'pending':
                raise ValueError('Matcher beliefs require a published result with the same score')
            if (belief.state == 'unresolved') != (result.score is None):
                raise ValueError('An unavailable score must produce an unresolved belief')
        elif belief.source == 'bev_scorer':
            if belief.state != 'unresolved' or belief.matcher_score is not None:
                raise ValueError('BEV scorer abstentions must be unresolved without a Matcher score')
        elif belief.source != 'local_cosine' or belief.matcher_score is not None:
            raise ValueError('Unknown or inconsistent belief provenance')
        key = belief.author_camera_id, belief.pair
        old = self._track_beliefs.get(key)
        if old == belief:
            return
        if old is not None and (old.state != 'pending' or belief.source != 'matcher'):
            raise ValueError('Only pending beliefs can be refined by the Matcher in this milestone')
        self._track_beliefs[key] = belief
        self._revision += 1
        self._identity_revision += 1

    def inspect_track_beliefs(self) -> tuple[TrackBelief, ...]:
        return tuple(value for _, value in sorted(self._track_beliefs.items()))

    def publish_request(self, request: MatchRequest) -> None:
        self._validate_pair(request.pair)
        if request.pair not in self._requests:
            self._requests[request.pair] = request
            self._revision += 1

    def inspect_requests(self, pending_only: bool = False) -> tuple[MatchRequest, ...]:
        return tuple(value for pair, value in sorted(self._requests.items())
                     if not pending_only or pair not in self._results)

    def publish_result(self, result: MatchResult) -> None:
        self._validate_pair(result.pair)
        if result.pair not in self._requests:
            raise ValueError('Matcher results require a request')
        old = self._results.get(result.pair)
        if old is not None and old != result:
            raise ValueError('Completed Matcher results are immutable')
        if old is None:
            self._results[result.pair] = result
            self._revision += 1

    def inspect_results(self) -> tuple[MatchResult, ...]:
        return tuple(value for _, value in sorted(self._results.items()))

    def publish_identity_view(self, view: IdentityView) -> None:
        members = [key for group in view.groups for key in group.members]
        if (view.author_camera_id not in {t.camera_id for t in self._tracks.values()}
                or any(key not in self._tracks for key in members) or len(set(members)) != len(members)
                or not 0 <= view.evidence_revision <= self._identity_revision):
            raise ValueError('Identity view has an unknown author, invalid members or an invalid revision')
        if self._views.get(view.author_camera_id) != view:
            self._views[view.author_camera_id] = view
            self._revision += 1

    def inspect_identity_views(self) -> tuple[IdentityView, ...]:
        return tuple(value for _, value in sorted(self._views.items()))

    def publish_camera_frame(self, frame: CameraFrame) -> None:
        """Publish immutable image evidence for a synchronized camera instant."""
        previous = self._camera_frames.get(frame.key)
        if previous is not None and previous != frame:
            raise ValueError(f'Camera frame already published with different content: {frame.key}')
        if previous is None:
            self._camera_frames[frame.key] = frame
            self._revision += 1

    def inspect_camera_frames(self, frame_id: str | None = None) -> tuple[CameraFrame, ...]:
        return tuple(frame for key, frame in sorted(self._camera_frames.items())
                     if frame_id is None or key[0] == frame_id)

    def publish_global_frame(self, frame_id: str,
                             observations: tuple[GlobalTrackObservation, ...]) -> None:
        """Publish one completed Matcher result, including an empty frame."""
        if not frame_id or any(observation.frame_id != frame_id for observation in observations):
            raise ValueError('Global observations must belong to the result frame')
        if len({observation.global_track_id for observation in observations}) != len(observations):
            raise ValueError('A global ID can appear at most once in a frame')
        if not any(key[0] == frame_id for key in self._camera_frames):
            raise ValueError('Camera frame evidence must be published before Matcher output')
        previous = self._global_frames.get(frame_id)
        if previous is not None and previous != observations:
            raise ValueError(f'Matcher result is immutable for frame {frame_id}')
        if previous is None:
            self._global_frames[frame_id] = tuple(observations)
            self._revision += 1

    def inspect_global_frames(self) -> tuple[tuple[str, tuple[GlobalTrackObservation, ...]], ...]:
        return tuple(sorted(self._global_frames.items()))
