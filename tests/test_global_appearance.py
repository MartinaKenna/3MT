"""Ambiguity, temporal support and downstream identity metric regression tests."""
import unittest
from types import SimpleNamespace
try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'Optional numpy required')
class AppearanceTests(unittest.TestCase):
    def test_rival_causes_abstention_but_disjoint_fragment_does_not(self):
        from identity.global_appearance import GlobalAppearanceConfig, GlobalAppearanceScorer
        tracks = [SimpleNamespace(key=(c,i), camera_id=c, embedding=(1.,0.)) for c,i in [(1,1),(2,1),(2,2)]]
        evidence = {t.key:{x:np.array([1.,0.]) for x in range(4)} for t in tracks}
        config = GlobalAppearanceConfig()
        scorer = GlobalAppearanceScorer(tracks,evidence,lambda a,b:True,config)
        self.assertIsNone(scorer.score(tracks[0],tracks[1]))
        evidence[tracks[2].key]={x:np.array([1.,0.]) for x in range(4,8)}
        evidence[tracks[0].key].update(evidence[tracks[2].key])
        scorer = GlobalAppearanceScorer(tracks,evidence,lambda a,b:True,config)
        self.assertEqual(scorer.score(tracks[0],tracks[1]),1.)
        self.assertEqual(scorer.score(tracks[0],tracks[2]),1.)

    def test_insufficient_evidence_and_config_validation(self):
        from identity.global_appearance import GlobalAppearanceConfig, GlobalAppearanceScorer
        a=SimpleNamespace(key=(1,1),camera_id=1,embedding=(1.,))
        b=SimpleNamespace(key=(2,1),camera_id=2,embedding=(1.,))
        evidence={t.key:{0:np.array([1.])} for t in (a,b)}
        self.assertIsNone(GlobalAppearanceScorer([a,b],evidence,lambda a,b:True,GlobalAppearanceConfig()).score(a,b))
        for kwargs in [dict(minimum_shared=1),dict(minimum_margin=float('nan')),dict(acceptance=2)]:
            with self.assertRaises(ValueError):GlobalAppearanceConfig(**kwargs)


class LinkEvaluationTests(unittest.TestCase):
    def test_unknown_links_are_not_counted_correct_and_missing_gt_stays_in_denominator(self):
        from global_evaluation import evaluate_links
        groups=[SimpleNamespace(identity_id='G1',members=((1,1),(2,2)))]
        rows=[dict(frame=str(f),camera=c,tracks=[dict(local_track_id=i)]) for f in range(3) for c,i in [(1,1),(2,2)]]
        frames=[]
        for f in range(3):
            for c,i in [(1,1),(2,2)]:
                matches=[] if f==2 and c==2 else [dict(track_id=i,reference_id=8 if f==1 and c==2 else 7)]
                frames.append(dict(frame=str(f),camera=c,matches=matches,references=[dict(reference_id=7),dict(reference_id=9)]))
        result=evaluate_links(groups,rows,dict(per_frame=frames))
        self.assertEqual(result['counts'],dict(correct=1,incorrect=1,unevaluable=1,reference_pairs=6,matched_reference_pairs=1))
        self.assertEqual(result['conditional_precision'],.5)
        self.assertAlmostEqual(result['reference_pair_recall'],1/6)
