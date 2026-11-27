"""Belief graph for the tuple center."""


import logging
import threading
import time
from collections import defaultdict

import networkx as nx
from threemt.tuple_center.clustering import gaec, kernighan_lin

log = logging.getLogger(__name__)


# GRAPH

class BeliefGraph:
    """Graph handler."""

    def __init__(self):
        self.g = nx.Graph()

        # Guards modifications of the graph and snapshots, never held while clustering,
        # so that snapshots do not wait for the clustering.
        self.edit_lock = threading.Lock()

    def add_tracklet(self, key):
        """Add node to graph."""
        with self.edit_lock:
            self.g.add_node(key)

    def add_belief(self, key_a, key_b, weight, source):
        """Add an edge to the graph, remembering which source produced it."""
        with self.edit_lock:
            self.g.add_edge(key_a, key_b, weight=weight, source=source)

    def stats(self):
        """Return number of nodes and number of edges."""
        return {'nodes': self.g.number_of_nodes(), 'edges': self.g.number_of_edges()}

    def snapshot(self, margin):
        """Return snapshot of the graph, with the edges awaiting review."""
        with self.edit_lock:
            nodes = list(self.g.nodes)
            edges = [(a, b, data["weight"], data["source"]) for a, b, data in self.g.edges(data=True)]
        uncertain = self.get_uncertain_edges(margin)
        return {
            "nodes": [
                {"camera_id": camera_id, "track_id": track_id}
                for camera_id, track_id in nodes
            ],
            "edges": [
                {
                    "a": {"camera_id": a[0], "track_id": a[1]},
                    "b": {"camera_id": b[0], "track_id": b[1]},
                    "weight": w,
                    "source": source,
                }
                for a, b, w, source in edges
            ],
            "uncertain": [
                {
                    "a": {"camera_id": a[0], "track_id": a[1]},
                    "b": {"camera_id": b[0], "track_id": b[1]},
                }
                for a, b, _, _ in uncertain
            ],
        }

    def cluster(self, refine):
        """Run correlation clustering to find identities = clusters.

        Run on a copy of the graph, so the graph can change meanwhile.
        """
        with self.edit_lock:
            graph = self.g.copy()

        start = time.perf_counter()
        labels = gaec(graph)
        gaec_time = time.perf_counter() - start
        if refine:
            start = time.perf_counter()
            labels = kernighan_lin(graph, labels)
            log.info('Clustered %d nodes, %d edges: gaec %.3fs, kernighan-lin %.3fs',
                     graph.number_of_nodes(), graph.number_of_edges(), gaec_time, time.perf_counter() - start)
        else:
            log.info('Clustered %d nodes, %d edges: gaec %.3fs',
                     graph.number_of_nodes(), graph.number_of_edges(), gaec_time)
        clusters = defaultdict(set)
        for node, label in labels.items():
            clusters[label].add(node)
        return list(clusters.values())

    def get_uncertain_edges(self, margin):
        """Return uncertain edges for matcher to review

        Return the center's edges whose weight is within margin of 0, most uncertain first.
        """
        with self.edit_lock:
            edges = [
                (a, b, data["weight"], data["source"])
                for a, b, data in self.g.edges(data=True)
                if data["source"] == "center" and abs(data["weight"]) <= margin
            ]
        return sorted(edges, key=lambda edge: abs(edge[2]))
