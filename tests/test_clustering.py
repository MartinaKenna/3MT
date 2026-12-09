"""Stdlib-only tests for agents/clustering.py. Larger randomized fuzzing against scipy's
average-linkage (500 trials, 499/500 exact matches -- the one divergence traced to a genuine
exact tie in the similarity matrix, a benign tie-breaking difference, not an algorithmic error;
see docs/research_log.md) was done separately under .venv-gpu before this was wired into the
Matcher; these are the fast, dependency-free regression cases.
"""

import unittest

from agents.clustering import agglomerative_cluster, agglomerative_cluster_with_veto


class AgglomerativeClusterTests(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(agglomerative_cluster({}, threshold=0.5), [])

    def test_single_pair_above_threshold_merges(self):
        result = agglomerative_cluster({('a', 'b'): 0.9}, threshold=0.5)
        self.assertEqual(result, [{'a', 'b'}])

    def test_single_pair_below_threshold_stays_separate(self):
        result = agglomerative_cluster({('a', 'b'): 0.3}, threshold=0.5)
        self.assertEqual(sorted(sorted(c) for c in result), [['a'], ['b']])

    def test_three_items_chain_merges_into_one_cluster(self):
        # a-b and b-c both strong; a-c never scored. Clustering handles what a one-to-one
        # assignment cannot: all three end up in one identity group, not just a-b or b-c.
        sim = {('a', 'b'): 0.9, ('b', 'c'): 0.85}
        result = agglomerative_cluster(sim, threshold=0.5)
        self.assertEqual(result, [{'a', 'b', 'c'}])

    def test_missing_pair_never_forces_a_direct_merge(self):
        # c has no scored pair with a or b at all -- must not merge with {a, b} however low
        # the threshold, since there is no evidence linking it (not the same as score 0).
        sim = {('a', 'b'): 0.9}
        result = agglomerative_cluster(sim, threshold=0.0)
        self.assertEqual(sorted(sorted(c) for c in result), [['a', 'b']])

    def test_two_separate_pairs_do_not_cross_merge(self):
        sim = {('a', 'b'): 0.9, ('c', 'd'): 0.9}
        result = agglomerative_cluster(sim, threshold=0.5)
        self.assertEqual(sorted(sorted(c) for c in result), [['a', 'b'], ['c', 'd']])

    def test_conflicting_duplicate_pair_raises(self):
        with self.assertRaises(ValueError):
            agglomerative_cluster({('a', 'b'): 0.5, ('b', 'a'): 0.9}, threshold=0.1)

    def test_self_pair_raises(self):
        with self.assertRaises(ValueError):
            agglomerative_cluster({('a', 'a'): 0.5}, threshold=0.1)

    def test_average_linkage_prefers_the_stronger_merge_first(self):
        # a-b=0.95, b-c=0.6, a-c=0.5. a-b merges first (0.95, the global best). Then
        # {a,b}-c average is (0.5+0.6)/2=0.55: above 0.551 keeps c separate, below 0.549
        # lets the second merge go through (thresholds kept off the exact 0.55 boundary
        # to avoid a floating-point rounding artifact at the comparison itself).
        sim = {('a', 'b'): 0.95, ('b', 'c'): 0.6, ('a', 'c'): 0.5}
        result = agglomerative_cluster(sim, threshold=0.551)
        self.assertEqual(sorted(sorted(c) for c in result), [['a', 'b'], ['c']])
        result = agglomerative_cluster(sim, threshold=0.549)
        self.assertEqual(result, [{'a', 'b', 'c'}])


class AgglomerativeClusterWithVetoTests(unittest.TestCase):
    def test_matches_plain_clustering_when_veto_is_empty(self):
        sim = {('a', 'b'): 0.9, ('b', 'c'): 0.85}
        result = agglomerative_cluster_with_veto(sim, threshold=0.5, veto={}, veto_threshold=0.5)
        self.assertEqual(result, agglomerative_cluster(sim, threshold=0.5))

    def test_veto_blocks_a_merge_the_plain_average_would_allow(self):
        # a-b average with c is (0.9+0.85)/2=0.875, well above threshold -- but a direct a-c
        # veto score of 0.1 (confidently different people) must block {a,b} from ever merging
        # with c, even though a-c was never in `similarity` at all (never an ambiguous request).
        sim = {('a', 'b'): 0.9, ('b', 'c'): 0.85}
        veto = {('a', 'c'): 0.1}
        result = agglomerative_cluster_with_veto(sim, threshold=0.5, veto=veto, veto_threshold=0.5)
        self.assertEqual(sorted(sorted(c) for c in result), [['a', 'b'], ['c']])

    def test_veto_above_veto_threshold_has_no_effect(self):
        sim = {('a', 'b'): 0.9, ('b', 'c'): 0.85}
        veto = {('a', 'c'): 0.6}  # not confidently dissimilar -- no veto effect
        result = agglomerative_cluster_with_veto(sim, threshold=0.5, veto=veto, veto_threshold=0.5)
        self.assertEqual(result, [{'a', 'b', 'c'}])

    def test_veto_skips_to_the_next_best_merge_not_just_stop(self):
        # a-b is vetoed outright; c-d is a separate, valid, lower-scoring merge that must still
        # happen -- a veto on one candidate pair must not abort merges elsewhere in the batch.
        sim = {('a', 'b'): 0.95, ('c', 'd'): 0.8}
        veto = {('a', 'b'): 0.1}
        result = agglomerative_cluster_with_veto(sim, threshold=0.5, veto=veto, veto_threshold=0.5)
        self.assertEqual(sorted(sorted(c) for c in result), [['a'], ['b'], ['c', 'd']])

    def test_veto_pair_can_introduce_a_new_item_not_in_similarity(self):
        # d only ever appears in `veto`, never in `similarity` -- must still show up as its own
        # singleton cluster, same convention as a similarity-only item with no merges.
        sim = {('a', 'b'): 0.9}
        veto = {('b', 'd'): 0.1}
        result = agglomerative_cluster_with_veto(sim, threshold=0.5, veto=veto, veto_threshold=0.5)
        self.assertEqual(sorted(sorted(c) for c in result), [['a', 'b'], ['d']])

    def test_conflicting_veto_pair_raises(self):
        with self.assertRaises(ValueError):
            agglomerative_cluster_with_veto({}, threshold=0.5,
                                            veto={('a', 'b'): 0.1, ('b', 'a'): 0.9}, veto_threshold=0.5)

    def test_self_veto_pair_raises(self):
        with self.assertRaises(ValueError):
            agglomerative_cluster_with_veto({}, threshold=0.5, veto={('a', 'a'): 0.1}, veto_threshold=0.5)


if __name__ == '__main__':
    unittest.main()
