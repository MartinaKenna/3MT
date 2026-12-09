"""Stdlib-only one-to-one (Hungarian) assignment, so agents/matcher.py stays importable
without scipy in the base .venv used by tests/ (see AGENTS.md: core architecture modules
stay standard-library). Validated against scipy.optimize.linear_sum_assignment on randomized
matrices before being wired into the Matcher (docs/research_log.md D48).
"""


def hungarian_min_cost(cost: list[list[float]]) -> list[int]:
    """Minimum-cost perfect assignment on a square cost matrix. Returns `col_for_row`
    where `col_for_row[i]` is the column assigned to row `i`. O(n^3) shortest-augmenting-
    path formulation with row/column potentials (the standard Kuhn-Munkres algorithm).
    """
    n = len(cost)
    if any(len(row) != n for row in cost):
        raise ValueError('hungarian_min_cost requires a square matrix')
    inf = float('inf')
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)  # p[j]: 1-indexed row currently assigned to 1-indexed column j (0 = none)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, -1
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j], way[j] = cur, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    col_for_row = [0] * n
    for j in range(1, n + 1):
        if p[j] != 0:
            col_for_row[p[j] - 1] = j - 1
    return col_for_row


def one_to_one_assignment(scores: dict[tuple, float]) -> set[tuple]:
    """Given scores for a sparse bipartite set of (row_key, col_key) candidate pairs,
    return the subset selected by a global one-to-one assignment maximizing total score
    (each row_key and each col_key selected at most once).

    This is a maximum-weight matching of ANY cardinality, not a maximum-CARDINALITY
    matching -- a row (or column) is left unmatched whenever every one of its available
    edges is worth less than leaving it unmatched costs nothing. A naive implementation
    that pads missing (row_key, col_key) combinations with a merely-large cost and asks
    for a full square assignment gets this wrong: on a square or near-square matrix it can
    still be forced to use a real but weak edge just to keep the assignment at maximum
    cardinality, even when leaving that row and column both unmatched (freeing the column
    for a much better edge elsewhere) scores higher overall. The standard fix (used here)
    gives every row and every column its own private, zero-cost "stay unmatched" dummy
    slot, so the solver only uses a real edge when it is actually worth more than nothing.
    """
    if not scores:
        return set()
    rows = sorted({key[0] for key in scores})
    cols = sorted({key[1] for key in scores})
    row_index = {key: i for i, key in enumerate(rows)}
    col_index = {key: j for j, key in enumerate(cols)}
    n_rows, n_cols = len(rows), len(cols)
    n = n_rows + n_cols
    forbidden = 1e6  # finite and >> any achievable total cost (real costs lie in [-1, 0]).
    cost = [[forbidden] * n for _ in range(n)]
    for (row_key, col_key), score in scores.items():
        cost[row_index[row_key]][col_index[col_key]] = -score  # maximize score == minimize -score
    for i in range(n_rows):
        cost[i][n_cols + i] = 0.0  # row i's own "stay unmatched" slot
    for j in range(n_cols):
        cost[n_rows + j][j] = 0.0  # column j's own "stay unmatched" slot
    for i in range(n_cols):
        for j in range(n_rows):
            cost[n_rows + i][n_cols + j] = 0.0  # dummy x dummy: never binding, must stay finite
    assignment = hungarian_min_cost(cost)
    selected = set()
    for i, j in enumerate(assignment):
        if i < n_rows and j < n_cols and (rows[i], cols[j]) in scores:
            selected.add((rows[i], cols[j]))
    return selected
