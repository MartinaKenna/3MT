"""Belief graph for the tuple center."""


import networkx as nx
from correlation_clustering.correlation import cluster_correlation_search


# GRAPH

class BeliefGraph:
    """Graph handler."""

    def __init__(self):
        self.g = nx.Graph()

    def add_tracklet(self, key):
        """Add node to graph."""
        self.g.add_node(key)

    def add_belief(self, key_a, key_b, weight):
        """Add an edge to the graph."""
        self.g.add_edge(key_a, key_b, weight=weight)

    def stats(self):
        """Return number of nodes and number of edges."""
        return {'nodes': self.g.number_of_nodes(), 'edges': self.g.number_of_edges()}

    def cluster(self):
        """Run correlation clustering.

        Each cluster is a singular identity.
        """
        return cluster_correlation_search(self.g)

    def get_frustrated_edges(self):
        """Cluster and return the frustrated edges, as (key_a, key_b, weight).

        An edge is frustrated when it disagrees with the clustering.
        """
        clusters, _ = self.cluster()
        cluster_of = {n: i for i, c in enumerate(clusters) for n in c}
        frustrated = []
        for a, b, weight in self.g.edges(data="weight"):
            believed_same = weight > 0
            clustered_same = cluster_of[a] == cluster_of[b]

            if believed_same != clustered_same:
                frustrated.append((a, b, weight))

        return frustrated
