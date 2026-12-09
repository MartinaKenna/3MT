"""Stdlib-only average-linkage agglomerative clustering, for the same reason
agents/assignment.py's Hungarian implementation is stdlib-only: agents/matcher.py must stay
importable without optional dependencies in the base .venv used by tests/ (AGENTS.md).

Motivation (docs/research_log.md, MTMC literature review): the project's own MTMMC paper and
three years of AI City Challenge MTMC-track results consistently find tracklet-level clustering
beating one-to-one (Hungarian) assignment for cross-camera association, specifically because
clustering has no built-in limit on how many tracks can merge into one identity -- unlike
Hungarian's one-match-per-track constraint, which cannot represent the same person legitimately
visible in more than two cameras' candidate pairs at once. This module is a second, independent
`assignment` mode for MatcherAgent, not a replacement for the Hungarian mode (D48).
"""


def agglomerative_cluster(similarity: dict[tuple, float], threshold: float) -> list[set]:
    """Group items into clusters by repeatedly merging the two different clusters with the
    highest average-linkage similarity, stopping when the best remaining merge's average
    similarity is below `threshold` (or only one cluster is left).

    `similarity` maps unordered pairs -- each key a 2-tuple of item keys, in EITHER order, every
    pair appearing at most once -- to a similarity score. A pair absent from `similarity` is
    treated as "never compared", not as a confirmed-dissimilar (zero) score: average-linkage
    only averages over pairs that were actually scored, so two clusters with zero scored pairs
    between them cannot be merged directly on this step (though they may still end up in the
    same cluster transitively, through an intermediate item merged into both).

    Items that appear in no pair at all are returned as their own singleton cluster.
    """
    lookup = {}
    items = set()
    for (a, b), score in similarity.items():
        if a == b:
            raise ValueError('A similarity pair must connect two different items')
        key = (a, b) if a < b else (b, a)
        if key in lookup and lookup[key] != score:
            raise ValueError(f'Conflicting similarity values for pair {key}')
        lookup[key] = score
        items.add(a)
        items.add(b)

    clusters = {item: frozenset((item,)) for item in items}
    cluster_ids = set(clusters.values())

    def cross_pairs(first: frozenset, second: frozenset):
        for a in first:
            for b in second:
                key = (a, b) if a < b else (b, a)
                if key in lookup:
                    yield lookup[key]

    while len(cluster_ids) > 1:
        best_score, best_pair = None, None
        ordered = sorted(cluster_ids, key=lambda c: sorted(c))
        for i, first in enumerate(ordered):
            for second in ordered[i + 1:]:
                scores = list(cross_pairs(first, second))
                if not scores:
                    continue
                average = sum(scores) / len(scores)
                if best_score is None or average > best_score:
                    best_score, best_pair = average, (first, second)
        if best_pair is None or best_score < threshold:
            break
        first, second = best_pair
        merged = first | second
        cluster_ids.discard(first)
        cluster_ids.discard(second)
        cluster_ids.add(merged)

    return [set(cluster) for cluster in cluster_ids]


def agglomerative_cluster_with_veto(similarity: dict[tuple, float], threshold: float,
                                    veto: dict[tuple, float], veto_threshold: float) -> list[set]:
    """Same merge procedure as `agglomerative_cluster`, but additionally refuses a merge if any
    known cross-pair between the two candidate clusters falls in `veto` below `veto_threshold` --
    explicit negative evidence actively blocking a merge, not just absent positive evidence.

    Motivation (docs/research_log.md D57/D58): a head-to-head comparison against a collaborator's
    `correlation_clustering`-based design (which treats confidently-dissimilar pairs as an active
    constraint, not silent absence) found that design winning by a wide margin once a data-leakage
    confound was removed, and losing less of its accuracy when the two algorithms were pushed onto
    genuinely unseen (harder) identities than this project's own `agglomerative_cluster`. This adds
    the same kind of negative-evidence awareness while keeping the fast, non-NP-hard greedy merge
    loop -- not full correlation clustering (which this project measured as ~13,000x slower on a
    like-for-like single-call comparison, D57), a bounded-cost compromise instead.

    `similarity` is the positive/ambiguous-evidence dict, same convention as `agglomerative_cluster`
    (only pairs worth considering for a merge). `veto` is a SEPARATE dict of pairs with a known
    score, which may include pairs absent from `similarity` (e.g. pairs a camera judged clearly
    dissimilar and never escalated as an ambiguous request) -- `agglomerative_cluster` had no way to
    see those at all; this function's caller is expected to have computed them separately.
    A pair in `veto` at or above `veto_threshold` has no effect (it is not negative evidence); only
    pairs below `veto_threshold` block a merge.
    """
    lookup = {}
    items = set()
    for (a, b), score in similarity.items():
        if a == b:
            raise ValueError('A similarity pair must connect two different items')
        key = (a, b) if a < b else (b, a)
        if key in lookup and lookup[key] != score:
            raise ValueError(f'Conflicting similarity values for pair {key}')
        lookup[key] = score
        items.add(a)
        items.add(b)

    veto_lookup = {}
    for (a, b), score in veto.items():
        if a == b:
            raise ValueError('A veto pair must connect two different items')
        key = (a, b) if a < b else (b, a)
        if key in veto_lookup and veto_lookup[key] != score:
            raise ValueError(f'Conflicting veto values for pair {key}')
        veto_lookup[key] = score
        items.add(a)
        items.add(b)

    clusters = {item: frozenset((item,)) for item in items}
    cluster_ids = set(clusters.values())

    def cross_pairs(first: frozenset, second: frozenset, table: dict):
        for a in first:
            for b in second:
                key = (a, b) if a < b else (b, a)
                if key in table:
                    yield table[key]

    def vetoed(first: frozenset, second: frozenset) -> bool:
        return any(score < veto_threshold for score in cross_pairs(first, second, veto_lookup))

    while len(cluster_ids) > 1:
        candidates = []
        ordered = sorted(cluster_ids, key=lambda c: sorted(c))
        for i, first in enumerate(ordered):
            for second in ordered[i + 1:]:
                scores = list(cross_pairs(first, second, lookup))
                if not scores:
                    continue
                average = sum(scores) / len(scores)
                if average >= threshold:
                    candidates.append((average, first, second))
        candidates.sort(key=lambda row: -row[0])
        chosen = next(((first, second) for _, first, second in candidates if not vetoed(first, second)), None)
        if chosen is None:
            break
        first, second = chosen
        merged = first | second
        cluster_ids.discard(first)
        cluster_ids.discard(second)
        cluster_ids.add(merged)

    return [set(cluster) for cluster in cluster_ids]
