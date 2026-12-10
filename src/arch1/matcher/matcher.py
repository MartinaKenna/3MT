"""A single pull-based Matcher and its replaceable pair-scoring adapter."""

import logging
from typing import Protocol

from arch1.models import LocalTrack, MatchResult, pair_id
from arch1.tuple_center.workspace import TupleCentre

LOGGER = logging.getLogger(__name__)


class PairScorer(Protocol):
    name: str

    def score(self, first: LocalTrack, second: LocalTrack) -> float | None: ...


class MatcherAgent:
    def __init__(self, workspace: TupleCentre, scorer: PairScorer | None = None) -> None:
        """Resolves each pending track pair independently against the scorer's own
        threshold. Unmatched or rejected pairs return score=None.
        """
        self.workspace, self.scorer = workspace, scorer

    def poll(self) -> tuple[MatchResult, ...]:
        requests = self.workspace.inspect_requests(pending_only=True)
        if requests and self.scorer is None:
            raise RuntimeError('Track-pair requests exist but no PairScorer is configured')
        results = []
        for request in requests:
            first, second = (self.workspace.get_track(key) for key in request.pair)
            score = self.scorer.score(first, second)
            reason = None if score is not None else 'Insufficient compatible evidence'
            result = MatchResult(request.pair, score, self.scorer.name, reason)
            self.workspace.publish_result(result)
            results.append(result)
            LOGGER.info('Matcher: %s -> %s (%s)', pair_id(request.pair), result.score, result.scorer)
        return tuple(results)
