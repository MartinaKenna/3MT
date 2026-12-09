"""A single pull-based Matcher and its replaceable pair-scoring adapter."""

import logging
from typing import Literal, Protocol

from agents.assignment import one_to_one_assignment
from agents.clustering import agglomerative_cluster, agglomerative_cluster_with_veto
from agents.models import (CameraFrame, GlobalTrackObservation, LocalTrack, MatchResult,
                          TrackPair, canonical_pair, pair_id)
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
    def __init__(self, workspace: TupleCentre, scorer: PairScorer | None = None,
                assignment: Literal['independent', 'hungarian', 'clustering', 'clustering_veto'] = 'independent',
                cluster_threshold: float | None = None, veto_threshold: float | None = None,
                veto_max_time_gap: float | None = None) -> None:
        """`assignment='hungarian'` makes every poll() batch resolve each camera-pair's
        pending requests as a single global one-to-one assignment (see
        agents/assignment.py) instead of accepting/rejecting each pair independently
        against the same threshold. Default is unchanged ('independent'), so every
        existing caller keeps its exact prior behavior.

        Hungarian assignment only changes WHICH candidate wins a contested track -- a
        pair that loses its slot to a higher-scoring competitor is reported with
        score=None (an abstention, like insufficient evidence), never forced to a
        fabricated low score. Within one poll() call this is a correct, deterministic
        global optimum (see docs/research_log.md D44/D48); across separate poll() calls,
        a track already matched in an earlier call is not excluded from a later call's
        assignment pool, so this assumes poll() is called once after all requests for a
        run are published -- the pattern every script in this project already uses.

        `assignment='clustering'` resolves the WHOLE batch's pending requests as one
        average-linkage clustering problem (see agents/clustering.py), not split by
        camera pair -- unlike Hungarian's one-match-per-track constraint, clustering can
        group more than two tracks (from more than two cameras) into one identity at
        once, which the MTMC literature finds beats one-to-one assignment specifically
        because it has no such per-track match limit (docs/research_log.md literature
        review). A pair whose two tracks end up in the same final cluster is reported
        with its real measured score, same as independent mode, so the existing
        `matcher_acceptance` threshold still has the final say; a pair split across
        different clusters is an abstention (score=None), the same convention Hungarian
        uses for a pair the global decision overrode. `cluster_threshold` sets the
        merge-stopping similarity (defaults to `matcher_acceptance` on first use via
        `poll()`'s caller, so clustering and independent mode agree on what counts as
        similar enough, unless explicitly set otherwise for a dedicated comparison).

        `assignment='clustering_veto'` is the same clustering as above, but additionally
        refuses to merge two clusters if any pair between them is confidently dissimilar
        (score below `veto_threshold`) -- negative evidence used as an active constraint,
        not silently dropped, the one documented advantage a collaborator's independent
        correlation-clustering design showed over plain average-linkage once a data-leakage
        confound was removed (docs/research_log.md D57/D58). Since `CameraAgent` only ever
        escalates "ambiguous" pairs as pending requests (a confidently-low score is simply
        never sent), the Matcher cannot see that negative evidence from `workspace.inspect_
        requests()` alone -- in this mode it additionally re-scores, itself, every other
        cross-camera pair among the tracks already involved in this batch's pending requests
        (bounded to that set, not every track in the whole workspace), gated by
        `veto_max_time_gap` the same way `agents/coordination.py`'s `compatible()` gates
        camera-local comparisons. `veto_threshold` defaults to `cluster_threshold` if not
        given (so "confidently dissimilar" is symmetric with "confidently similar" unless
        set otherwise); this is NOT full correlation clustering (no NP-hard global search,
        measured at ~13,000x this method's per-call cost in D57) -- a bounded-cost
        compromise, opt-in, the pre-existing 'clustering' mode's behavior is unchanged.
        """
        self.workspace, self.scorer, self.assignment = workspace, scorer, assignment
        self.cluster_threshold = cluster_threshold
        self.veto_threshold = veto_threshold
        self.veto_max_time_gap = veto_max_time_gap

    def poll(self) -> tuple[MatchResult, ...]:
        requests = self.workspace.inspect_requests(pending_only=True)
        if requests and self.scorer is None:
            raise RuntimeError('Track-pair requests exist but no PairScorer is configured')
        scored = {}
        for request in requests:
            first, second = (self.workspace.get_track(key) for key in request.pair)
            scored[request.pair] = (first, second, self.scorer.score(first, second))
        selected = None
        if self.assignment == 'hungarian':
            selected = self._select_assignment(scored)
        elif self.assignment == 'clustering':
            selected = self._select_clusters(scored, self.cluster_threshold)
        elif self.assignment == 'clustering_veto':
            selected = self._select_clusters_with_veto(scored, self.cluster_threshold, self.scorer,
                                                        self.veto_threshold, self.veto_max_time_gap)
        results = []
        for pair, (first, second, score) in scored.items():
            reason = None
            if score is None:
                reason = 'Insufficient compatible evidence'
            elif selected is not None and pair not in selected:
                score, reason = None, ('Lost one-to-one assignment to a higher-scoring competitor'
                                       if self.assignment == 'hungarian' else
                                       'Separated into different clusters by the global decision')
            result = MatchResult(pair, score, self.scorer.name, reason)
            self.workspace.publish_result(result)
            results.append(result)
            LOGGER.info('Matcher: %s -> %s (%s)', pair_id(pair), result.score, result.scorer)
        return tuple(results)

    @staticmethod
    def _select_assignment(scored: dict) -> set[TrackPair]:
        """Group this batch's scored pairs by the (unordered) pair of camera IDs they
        connect -- each camera pair gets its own independent one-to-one assignment,
        since tracks in different camera pairs never compete for the same slot."""
        groups: dict[frozenset, dict[tuple, float]] = {}
        for pair, (first, second, score) in scored.items():
            if score is None:
                continue
            group = groups.setdefault(frozenset((first.camera_id, second.camera_id)), {})
            group[(first.key, second.key)] = score
        selected = set()
        for group_scores in groups.values():
            for row_key, col_key in one_to_one_assignment(group_scores):
                selected.add(canonical_pair(row_key, col_key))
        return selected

    @staticmethod
    def _select_clusters(scored: dict, threshold: float | None) -> set[TrackPair]:
        """Cluster every track with any scored pending request in this batch together,
        regardless of how many distinct cameras are involved -- deliberately NOT split
        by camera pair, since spanning more than two cameras at once is clustering's
        documented advantage over Hungarian. A pair is selected only if both its tracks
        land in the same final cluster."""
        if threshold is None:
            raise ValueError("assignment='clustering' requires cluster_threshold "
                            "(pass it explicitly, or have the caller default it to "
                            "the coordination config's matcher_acceptance)")
        similarity = {}
        for pair, (first, second, score) in scored.items():
            if score is not None:
                similarity[(first.key, second.key)] = score
        clusters = agglomerative_cluster(similarity, threshold)
        cluster_index = {key: i for i, cluster in enumerate(clusters) for key in cluster}
        selected = set()
        for pair, (first, second, score) in scored.items():
            if score is not None and cluster_index.get(first.key) == cluster_index.get(second.key):
                selected.add(pair)
        return selected

    @staticmethod
    def _select_clusters_with_veto(scored: dict, threshold: float | None, scorer: 'PairScorer',
                                   veto_threshold: float | None, max_time_gap: float | None) -> set[TrackPair]:
        """Same grouping as `_select_clusters`, but the Matcher itself additionally re-scores
        every OTHER cross-camera, time-compatible pair among the tracks already involved in this
        batch (not just the ones `CameraAgent` escalated as ambiguous requests), so confidently
        dissimilar pairs -- which never become a pending request at all -- can still act as a
        veto on a merge. Bounded to this batch's own tracks, not every track in the workspace."""
        if threshold is None:
            raise ValueError("assignment='clustering_veto' requires cluster_threshold")
        veto_threshold = threshold if veto_threshold is None else veto_threshold
        similarity = {}
        tracks: dict = {}
        for pair, (first, second, score) in scored.items():
            tracks[first.key] = first
            tracks[second.key] = second
            if score is not None:
                similarity[(first.key, second.key)] = score
        veto = {}
        keys = sorted(tracks)
        for i, key_a in enumerate(keys):
            for key_b in keys[i + 1:]:
                if (key_a, key_b) in similarity or (key_b, key_a) in similarity:
                    continue
                track_a, track_b = tracks[key_a], tracks[key_b]
                if track_a.camera_id == track_b.camera_id:
                    continue
                gap = max(track_a.start_time, track_b.start_time) - min(track_a.end_time, track_b.end_time)
                if max_time_gap is not None and gap > max_time_gap:
                    continue
                extra_score = scorer.score(track_a, track_b)
                if extra_score is not None:
                    veto[(key_a, key_b)] = extra_score
        print(f'Matcher (clustering_veto): {len(similarity)} similarity pairs, {len(veto)} veto pairs '
             f'({sum(1 for v in veto.values() if v < veto_threshold)} below veto_threshold={veto_threshold:.3f})',
             flush=True)
        clusters = agglomerative_cluster_with_veto(similarity, threshold, veto, veto_threshold)
        cluster_index = {key: i for i, cluster in enumerate(clusters) for key in cluster}
        selected = set()
        for pair, (first, second, score) in scored.items():
            if score is not None and cluster_index.get(first.key) == cluster_index.get(second.key):
                selected.add(pair)
        return selected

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
