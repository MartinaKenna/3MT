"""Belief graph for the tuple center."""


import threading

import networkx as nx
from correlation_clustering.correlation import cluster_correlation_search


# GRAPH

class BeliefGraph:
    """Graph handler."""

    def __init__(self):
        self.g = nx.Graph()

        # Guards modifications of the graph and snapshots, never held while clustering,
        # so that snapshots do not wait for the clustering.
        self.edit_lock = threading.Lock()

        # Cached frustrated edges
        # The cache is set to None at initialization and when the graph is modified
        # to signal that the frustrated edges need to be recomputed.
        self.frustrated_cache = None

    def add_tracklet(self, key):
        """Add node to graph."""
        with self.edit_lock:
            self.g.add_node(key)
        self.frustrated_cache = None

    def add_belief(self, key_a, key_b, weight, source):
        """Add an edge to the graph, remembering which source produced it."""
        with self.edit_lock:
            self.g.add_edge(key_a, key_b, weight=weight, source=source)
        self.frustrated_cache = None

    def stats(self):
        """Return number of nodes and number of edges."""
        return {'nodes': self.g.number_of_nodes(), 'edges': self.g.number_of_edges()}

    def snapshot(self):
        """Return snapshot of the graph."""
        with self.edit_lock:
            nodes = list(self.g.nodes)
            edges = [(a, b, data["weight"], data["source"]) for a, b, data in self.g.edges(data=True)]
        frustrated = self.frustrated_cache or []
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
            "frustrated": [
                {
                    "a": {"camera_id": a[0], "track_id": a[1]},
                    "b": {"camera_id": b[0], "track_id": b[1]},
                }
                for a, b, _, _ in frustrated
            ],
        }

    def cluster(self):
        """Run correlation clustering.

        Each cluster is a singular identity.
        """
        return cluster_correlation_search(self.g)

    def get_frustrated_edges(self):
        """Cluster and return the frustrated edges from the center.

        The edges are returned as (key_a, key_b, weight, source).
        An edge is frustrated when it disagrees with the clustering.
        All edges take pare in the clustering.

        The result is cached until the graph is modified.
        """
        if self.frustrated_cache is not None:
            return self.frustrated_cache
        else:
            clusters, _ = self.cluster()
            cluster_of = {n: i for i, c in enumerate(clusters) for n in c}
            frustrated = []
            for a, b, data in self.g.edges(data=True):
                # Only keep the center's edges
                if data["source"] != "center":
                    continue

                believed_same = data["weight"] > 0
                clustered_same = cluster_of[a] == cluster_of[b]

                if believed_same != clustered_same:
                    frustrated.append((a, b, data["weight"], data["source"]))

            self.frustrated_cache = frustrated
            return frustrated
