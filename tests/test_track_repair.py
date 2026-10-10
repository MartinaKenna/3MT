import unittest
from agents.models import LocalTrack, TrackSample
from tracking.track_utils import merge_fragments


class TrackRepairTests(unittest.TestCase):
    def _track(self, camera, ident, start, end, vector):
        samples = tuple(TrackSample(str(i), float(i), (i, 0, i + 10, 20))
                        for i in range(int(start), int(end) + 1))
        return LocalTrack(camera, ident, start, end, tuple(vector), samples,
                          embedding_kind='osnet')

    def test_merges_adjacent_compatible_fragments(self):
        tracks, lineage = merge_fragments([
            self._track(1, 1, 0, 1, (1, 0)),
            self._track(1, 2, 2, 3, (.99, .1)),
        ], max_gap=1.1, minimum_similarity=.9)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(len(lineage), 1)
        self.assertEqual(len(tracks[0].samples), 4)

    def test_does_not_merge_overlapping_or_dissimilar_fragments(self):
        tracks, lineage = merge_fragments([
            self._track(1, 1, 0, 2, (1, 0)),
            self._track(1, 2, 2, 3, (0, 1)),
        ], max_gap=2, minimum_similarity=.8)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(lineage, [])


if __name__ == '__main__':
    unittest.main()
