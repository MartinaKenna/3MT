"""Handles completed tracks and identity views for a single camera. Uses workspace
state only, with no image or annotation dependencies.
"""

from dataclasses import replace
from itertools import combinations
import logging

from arch1.models import (CoordinationConfig, IdentityConflict, IdentityGroup, IdentityView,
                           LocalTrack, MatchRequest, TrackBelief, TrackPair,
                           canonical_pair, cosine_similarity)
from arch1.tuple_center.workspace import TupleCentre

LOGGER = logging.getLogger(__name__)


def compatible(first: LocalTrack, second: LocalTrack, config: CoordinationConfig) -> bool:
    gap = max(first.start_time, second.start_time) - min(first.end_time, second.end_time)
    return first.camera_id != second.camera_id and gap <= config.max_time_gap


def compare_tracks(camera_id: int, workspace: TupleCentre, config: CoordinationConfig) -> tuple[TrackBelief, ...]:
    tracks = workspace.inspect_tracks()
    known = {(b.author_camera_id, b.pair) for b in workspace.inspect_track_beliefs()}
    scores = {}
    # Each camera computes only pairs containing its own tracks.
    for own in tracks:
        if own.camera_id != camera_id or own.embedding is None:
            continue
        for other in tracks:
            if not compatible(own, other, config):
                continue
            if other.embedding is None or own.embedding_kind != other.embedding_kind:
                continue
            if len(own.embedding) != len(other.embedding):
                LOGGER.warning('Skipping incompatible embedding dimensions: %s / %s', own.key, other.key)
                continue
            scores[canonical_pair(own.key, other.key)] = cosine_similarity(own.embedding, other.embedding)
    created = []
    # Index scores by endpoint so the alternatives lookup below is O(pairs sharing an
    # endpoint) instead of O(all scored pairs) , the latter made this step quadratic
    # in the number of scored pairs for cameras with many candidates.
    by_endpoint: dict = {}
    for p, s in scores.items():
        by_endpoint.setdefault(p[0], []).append((p, s))
        by_endpoint.setdefault(p[1], []).append((p, s))
    for pair, score in sorted(scores.items()):
        if (camera_id, pair) in known or score < config.review_threshold:
            continue
        # Compare alternatives sharing an endpoint, within the same two cameras.
        camera_pair = {pair[0][0], pair[1][0]}
        seen_pairs = set()
        alternatives = []
        for p, s in by_endpoint[pair[0]] + by_endpoint[pair[1]]:
            if p == pair or p in seen_pairs:
                continue
            seen_pairs.add(p)
            if {p[0][0], p[1][0]} == camera_pair and (set(p) & set(pair)):
                alternatives.append(s)
        clear = not alternatives or score - max(alternatives) > config.ambiguity_margin
        state = 'accepted' if score >= config.local_acceptance and clear else 'pending'
        belief = TrackBelief(camera_id, pair, score, state)
        workspace.publish_track_belief(belief)
        if state == 'pending':
            workspace.publish_request(MatchRequest(pair))
        created.append(belief)
        LOGGER.info('Camera %s: %s cosine=%.3f -> %s', camera_id, pair, score, state)
    return tuple(created)


def consume_results(camera_id: int, workspace: TupleCentre, config: CoordinationConfig) -> tuple[TrackBelief, ...]:
    results = {r.pair: r for r in workspace.inspect_results()}
    updated = []
    for belief in workspace.inspect_track_beliefs():
        if belief.author_camera_id != camera_id or belief.state != 'pending' or belief.pair not in results:
            continue
        result = results[belief.pair]
        state = 'unresolved' if result.score is None else 'accepted' if result.score >= config.matcher_acceptance else 'rejected'
        refined = replace(belief, state=state,
                          source='matcher', matcher_score=result.score)
        workspace.publish_track_belief(refined)
        updated.append(refined)
        LOGGER.info('Camera %s consumed Matcher %s: %s -> %s', camera_id, belief.pair, result.score, refined.state)
    return tuple(updated)


def resolve_view(camera_id: int, tracks: tuple[LocalTrack, ...],
                 beliefs: tuple[TrackBelief, ...], evidence_revision: int = 0) -> IdentityView:
    """Builds deterministic components without comparing embeddings. Rejects any component
    containing conflicting links, rather than choosing an arbitrary merge
    """
    lookup = {track.key: track for track in tracks}
    components = {key: {key} for key in lookup}
    negative = {b.pair for b in beliefs if b.state == 'rejected'}
    positive = sorted({b.pair for b in beliefs if b.state == 'accepted'})
    for pair in positive:
        left, right = pair
        members = components[left] | components[right]
        for key in members:
            components[key] = members
    proposed = sorted({tuple(sorted(members)) for members in components.values()})
    groups, conflicts = [], []
    for members in proposed:
        reason = None
        if any(a in members and b in members for a, b in negative):
            reason = 'Rejected pair would become linked (possibly transitively)'
        else:
            for a, b in combinations(sorted(members), 2):
                first, second = lookup[a], lookup[b]
                if (a != b and a[0] == b[0] and
                        max(first.start_time, second.start_time) <= min(first.end_time, second.end_time)):
                    reason = 'Different simultaneous tracks from the same camera'
                    break
        if reason:
            conflicts.extend(IdentityConflict(pair, reason) for pair in positive
                             if pair[0] in members and pair[1] in members)
            groups.extend((key,) for key in members)
        else:
            groups.append(members)
    groups.sort()
    return IdentityView(camera_id, tuple(
        IdentityGroup(f'G-C{members[0][0]:02d}-T{members[0][1]:03d}', members) for members in groups),
        tuple(conflicts), evidence_revision)
