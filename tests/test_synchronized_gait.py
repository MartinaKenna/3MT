"""Shared-time evidence contracts without downloaded model weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'Optional numpy is not installed')
class SynchronizedGaitTests(unittest.TestCase):
    def test_only_common_masks_reach_encoder(self):
        from reid.gait import SynchronizedGaitScorer
        seen = []
        encoder = SimpleNamespace(encode=lambda masks: (seen.append(masks.copy()) or (1., 0.)))
        with TemporaryDirectory() as folder:
            tracks = []
            for camera, times in [(1, [0, 1, 2, 3]), (2, [1, 2, 3, 4])]:
                path = Path(folder)/f'{camera}.npz'
                np.savez(path, timestamps=times, masks=np.array(times))
                tracks.append(SimpleNamespace(key=(camera, 1), evidence_ref=str(path)))
            scorer = SynchronizedGaitScorer(encoder, 3, 2.)
            self.assertEqual(scorer.score(*tracks), 1.)
            self.assertEqual([x.tolist() for x in seen], [[1, 3], [2], [1, 3], [2]])
            self.assertEqual(scorer.diagnostics[0]['shared_masks'], 3)
            self.assertIsNone(SynchronizedGaitScorer(encoder, 4).score(*tracks))
            self.assertIsNone(SynchronizedGaitScorer(encoder, 3, 3.).score(*tracks))
            self.assertEqual(len(seen), 4)

    def test_missing_or_invalid_evidence(self):
        from reid.gait import SynchronizedGaitScorer
        scorer = SynchronizedGaitScorer(None)
        missing = SimpleNamespace(key=(1, 1), evidence_ref=None)
        self.assertIsNone(scorer.score(missing, missing))
        with TemporaryDirectory() as folder:
            path = Path(folder)/'bad.npz'
            np.savez(path, timestamps=[1, 1], masks=[1, 2])
            bad = SimpleNamespace(key=(2, 1), evidence_ref=str(path))
            with self.assertRaises(ValueError):
                scorer.score(bad, bad)
        for count, span in [(1, 0), (3, float('nan')), (3, -1)]:
            with self.assertRaises(ValueError):
                SynchronizedGaitScorer(None, count, span)
