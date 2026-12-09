"""Stdlib-only tests for agents/assignment.py. Larger randomized fuzzing against scipy
and brute force was done separately under .venv-gpu before this was wired into the
Matcher (docs/research_log.md D48); these are the fast, dependency-free regression
cases, including the one that caught a real bug in an earlier version of this module.
"""

import unittest

from agents.assignment import hungarian_min_cost, one_to_one_assignment


class HungarianMinCostTests(unittest.TestCase):
    def test_simple_square_matrix(self):
        # Optimal: row0->col1 (1), row1->col0 (1), total 2 -- not the diagonal (10 each).
        cost = [[10, 1], [1, 10]]
        assignment = hungarian_min_cost(cost)
        total = sum(cost[i][assignment[i]] for i in range(2))
        self.assertEqual(total, 2)
        self.assertEqual(sorted(assignment), [0, 1])

    def test_rejects_non_square_matrix(self):
        with self.assertRaises(ValueError):
            hungarian_min_cost([[1, 2, 3], [4, 5, 6]])


class OneToOneAssignmentTests(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(one_to_one_assignment({}), set())

    def test_single_pair(self):
        self.assertEqual(one_to_one_assignment({('r0', 'c0'): 0.9}), {('r0', 'c0')})

    def test_one_to_one_constraint_enforced(self):
        # Two rows both prefer c0; only the higher-scoring one may win it.
        scores = {('r0', 'c0'): 0.9, ('r1', 'c0'): 0.6, ('r1', 'c1'): 0.5}
        selected = one_to_one_assignment(scores)
        self.assertEqual(selected, {('r0', 'c0'), ('r1', 'c1')})

    def test_leaving_a_node_unmatched_can_beat_a_full_matching(self):
        # Regression test for a real bug: a naive implementation that pads missing
        # combinations with merely a large cost (instead of a true zero-cost "stay
        # unmatched" option) forces every row into SOME column once the matrix is
        # square, even when that is worse than leaving a row unmatched. Here, matching
        # all three rows forces r0 onto its weak edge (0.239) to free c1 for r1, for a
        # worse total than matching only r0-c1 and r2-c2 and leaving r1 unmatched.
        scores = {
            ('r0', 'c0'): 0.452, ('r0', 'c1'): 0.915, ('r0', 'c3'): 0.239,
            ('r1', 'c1'): 0.367,
            ('r2', 'c1'): 0.379, ('r2', 'c2'): 0.248,
            ('r3', 'c0'): 0.911, ('r3', 'c2'): 0.288, ('r3', 'c3'): 0.601,
        }
        selected = one_to_one_assignment(scores)
        total = sum(scores[p] for p in selected)
        self.assertAlmostEqual(total, 0.911 + 0.915 + 0.248, places=6)
        self.assertEqual(selected, {('r3', 'c0'), ('r0', 'c1'), ('r2', 'c2')})

    def test_missing_combination_never_selected(self):
        # (r1, c1) is never offered a score, so it must never appear in the output
        # even though r1 and c1 are each individually available to other partners.
        scores = {('r0', 'c0'): 0.5, ('r0', 'c1'): 0.4, ('r1', 'c0'): 0.3}
        selected = one_to_one_assignment(scores)
        self.assertNotIn(('r1', 'c1'), selected)
        rows_used = {r for r, _ in selected}
        cols_used = {c for _, c in selected}
        self.assertEqual(len(rows_used), len(selected))
        self.assertEqual(len(cols_used), len(selected))


if __name__ == '__main__':
    unittest.main()
