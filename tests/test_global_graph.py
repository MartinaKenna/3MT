import unittest
from types import SimpleNamespace
from identity.global_graph import (GlobalGraphConfig, build_edges, build_edges_from_beliefs,
                          groups_from_edges, select_edges)


class GraphTests(unittest.TestCase):
    def t(self,c,i,start=0,end=10):
        return SimpleNamespace(key=(c,i),camera_id=c,start_time=start,end_time=end)

    def test_weighted_evidence_selects_high_confidence_edge(self):
        tracks=[self.t(1,1),self.t(2,2),self.t(2,3)]
        entries={((1,1),(2,2)):{'score':.95},((1,1),(2,3)):{'score':.70}}
        edges=build_edges(tracks,entries,config=GlobalGraphConfig(geometry_weight=0,temporal_weight=0,acceptance=.8))
        selected,rejected,_=select_edges(edges,tracks,GlobalGraphConfig(geometry_weight=0,temporal_weight=0,acceptance=.8))
        self.assertEqual([e.pair for e in selected],[((1,1),(2,2))])
        self.assertEqual(groups_from_edges(tracks,selected)[0],((1,1),(2,2)))
        self.assertEqual(len(rejected),1)

    def test_competing_same_camera_edge_is_rejected(self):
        tracks=[self.t(1,1),self.t(1,2),self.t(2,3)]
        entries={((1,1),(2,3)):{'score':.9},((1,2),(2,3)):{'score':.88}}
        edges=build_edges(tracks,entries,config=GlobalGraphConfig(geometry_weight=0,temporal_weight=0,acceptance=.8))
        selected,rejected,conflicts=select_edges(edges,tracks,GlobalGraphConfig(geometry_weight=0,temporal_weight=0,acceptance=.8))
        self.assertEqual(len(selected),1); self.assertEqual(len(conflicts),1); self.assertEqual(len(rejected),1)

    def test_only_accepted_matcher_beliefs_enter_graph(self):
        tracks=[self.t(1,1),self.t(2,1),self.t(2,2)]
        beliefs=[
            {'pair': ((1,1),(2,1)), 'state': 'accepted', 'matcher_score': .9},
            {'pair': ((1,1),(2,2)), 'state': 'rejected', 'matcher_score': .99},
        ]
        edges=build_edges_from_beliefs(tracks,beliefs,config=GlobalGraphConfig(
            appearance_weight=1,geometry_weight=0,temporal_weight=0,acceptance=0))
        self.assertEqual([edge.pair for edge in edges],[((1,1),(2,1))])


if __name__=='__main__': unittest.main()
