"""Belief graph for the tuple center."""


import networkx as nx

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
        self.add_edge(key_a, key_b, weight=weight)

    def stats(self):
        """Return number of nodes and number of edges."""
        return {'nodes': self.g.number_of_nodes(), 'edges': self.g.number_of_edges()}


