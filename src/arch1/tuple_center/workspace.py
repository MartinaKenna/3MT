"""A small shared in-memory workspace for a sequential, single-process demo."""

import logging
import math

from arch1.models import (IdentityView, LocalTrack, MatchRequest,
                           MatchResult, TrackBelief, TrackKey, TrackPair, canonical_pair)

LOGGER = logging.getLogger(__name__)


class TupleCentre:
    """Store immutable observations without assigning global identities."""

    def __init__(self) -> None:
        self._tracks: dict[TrackKey, LocalTrack] = {}
        self._track_beliefs: dict[tuple[int, TrackPair], TrackBelief] = {}
        self._requests: dict[TrackPair, MatchRequest] = {}
        self._results: dict[TrackPair, MatchResult] = {}
        self._views: dict[int, IdentityView] = {}
        self._revision = 0
        self._identity_revision = 0

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def identity_revision(self) -> int:
        """Changes only when the inputs to identity projection change."""
        return self._identity_revision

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
