"""Correlation clustering of the belief graph.

PROBLEM: find clustering that minimizes disagreement
    disagreement = sum of positive inter-custer weights and sum of abs negative intra-cluster weights
    NP-hard so approximate solution is needed

SOLUTION:
    GAEC (Greedy Additive Edge Contractions) = greedy clustering by contracting edges with positive weight
    +
    KL (Kernighan-Lin) Refinement = execute optimal node moves between clusters
    GAEC is cheap while KL is expensive. We make KL optional

Keep the clustering machinery in its own file to avoid making a mess in the graph file.
"""

import heapq # Use heaps with lazy deletion for efficient retrieval of optimal moves
import itertools
from collections import defaultdict


def gaec(graph):
    """GAEC step: return the cluster label of each node. """
    # Initialize cluster assignment and member set
    labels = {node: node for node in graph}
    members = {node: {node} for node in graph}

    # Initialize inter-cluster weights
    between = {node: defaultdict(float) for node in graph}
    for a, b, w in graph.edges(data="weight"):
        between[a][b] += w
        between[b][a] += w

    # Create max heap to efficiently locally optical contractions
    heap = [(-w, a, b) for a, b, w in graph.edges(data="weight") if w > 0]
    heapq.heapify(heap)

    # Greedy search
    while heap:
        neg_w, a, b = heapq.heappop(heap)
        # Lazy deletion
        if a not in members or b not in members or between[a][b] != -neg_w:
            continue

        # Merge smaller cluster for efficiency
        if len(members[a]) < len(members[b]):
            a, b = b, a

        # Merge and push new associated pairs
        for c, w in between.pop(b).items():
            del between[c][b]
            if c != a:
                between[a][c] += w
                between[c][a] = between[a][c]
                if between[a][c] > 0:
                    heapq.heappush(heap, (-between[a][c], a, c))
        for node in members[b]:
            labels[node] = a
        members[a] |= members.pop(b)

    return labels


def kl_best_move(graph, labels, node, new_labels):
    """Return gain and target cluster of localy optimal node move."""
    # Total weight between the node and each cluster that contains one of its neighbours
    weight_to = defaultdict(float)
    for neighbour, data in graph[node].items():
        weight_to[labels[neighbour]] += data["weight"]
    # Toal weight between the node and other nodes in its cluster
    own = weight_to.pop(labels[node], 0.0)

    # Moving to cluster c turns the weight to c from cut into kept,
    # and the weight to the own cluster from kept into cut,
    # so the disagreement decreases by weight_to[c] - own
    target, w = max(weight_to.items(), key=lambda item: item[1], default=(None, 0.0))
    if target is None or w < 0:
        return -own, next(new_labels)
    return w - own, target


def kernighan_lin(graph, labels, max_iter=10):
    """KL Refinement, in at most max_iter passes."""
    # Bookkeeping for new labels and version history of each node
    new_labels = itertools.count()
    versions = itertools.count()

    # Iterate until there is no improvement, or max_iter passes ran
    for _ in range(max_iter):
        # Best move max heap
        heap, version = [], {}

        def push(node):
            """Queue the node's best move."""
            gain, target = kl_best_move(graph, labels, node, new_labels)
            version[node] = next(versions) # Make old versions outdated for lazy deletion
            heapq.heappush(heap, (-gain, version[node], node, target))

        # Push all nodes
        for node in graph:
            push(node)

        # moved: nodes already moved in this pass, each node moves at most once
        # history of the nodes so we can rewind non-peak moves
        moved, history = set(), []

        # Track peak
        gain = best_gain = 0.0
        best_len = 0

        # Try all best moves
        while heap:
            neg_gain, v, node, target = heapq.heappop(heap)
            # Skip nodes already moved, and entries outdated by a neighbour's move
            if node in moved or version[node] != v:
                continue

            history.append((node, labels[node]))
            labels[node] = target
            moved.add(node)
            gain -= neg_gain
            if gain > best_gain + 1e-9: # Keep a margin to avoid pointless moves
                best_gain, best_len = gain, len(history)
            for neighbour in graph[node]:
                if neighbour not in moved:
                    push(neighbour)

        # Undo the moves after the best point
        for node, label in reversed(history[best_len:]):
            labels[node] = label

        # A pass without any improvement means a local optimum
        if best_len == 0:
            break
    return labels
