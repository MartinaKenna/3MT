import json
from pathlib import Path
import tempfile
import unittest

from identity.bev_association import BEVAssociationConfig, SynchronizedBEVScorer
from agents.models import LocalTrack, TrackSample
from identity.wildtrack_idf1 import evaluate_wildtrack_idf1


def make_track(camera, track_id, offset=0.0, embedding=(1.0, 0.0)):
    samples = tuple(TrackSample(f'{i:08d}', float(i), (10, 10, 20, 30),
                                (1.0 + offset, 2.0)) for i in range(4))
    return LocalTrack(camera, track_id, 0.0, 3.0, embedding, samples,
                      embedding_kind='test')


class BEVScorerTests(unittest.TestCase):
    def test_geometry_and_synchronized_appearance_support_a_candidate(self):
        first = make_track(1, 1)
        second = make_track(2, 1, offset=.05)
        scorer = SynchronizedBEVScorer([first, second], config=BEVAssociationConfig(minimum_score=.4))
        score = scorer.score(first, second)
        self.assertIsNotNone(score)
        self.assertGreaterEqual(score, .4)

    def test_distant_tracklet_is_withheld(self):
        first = make_track(1, 1)
        second = make_track(2, 1, offset=10.0)
        scorer = SynchronizedBEVScorer([first, second])
        self.assertIsNone(scorer.score(first, second))

    def test_equal_competing_tracks_cause_abstention(self):
        first = make_track(1, 1)
        second = make_track(2, 1)
        competitor = make_track(2, 2)
        scorer = SynchronizedBEVScorer([first, second, competitor])
        self.assertIsNone(scorer.score(first, second))


class WildtrackIdf1Tests(unittest.TestCase):
    def test_fused_two_camera_estimate_counts_once_and_preserves_global_id(self):
        # positionID 480*440 + 200 corresponds to (2.0, 2.0) meters.
        frame = '00000005'
        gt_id = 14
        position_id = 480 * 440 + 200
        tracks = [
            {'camera_id': 1, 'local_track_id': 1, 'samples': [
                {'frame_id': frame, 'timestamp': .5, 'ground_xy': [2.0, 2.0]}]},
            {'camera_id': 2, 'local_track_id': 7, 'samples': [
                {'frame_id': frame, 'timestamp': .5, 'ground_xy': [2.1, 2.0]}]},
        ]
        rows = [{'frame': frame, 'camera': 1}, {'frame': frame, 'camera': 2}]
        groups = [{'identity_id': 'global-1', 'members': [[1, 1], [2, 7]]}]
        with tempfile.TemporaryDirectory() as temporary:
            annotations = Path(temporary)
            (annotations / f'{frame}.json').write_text(json.dumps([
                {'personID': gt_id, 'positionID': position_id, 'views': []}]), encoding='utf-8')
            result = evaluate_wildtrack_idf1(tracks, rows, groups, annotations)
        self.assertEqual(result['ground_truth_detections'], 1)
        self.assertEqual(result['predicted_global_detections'], 1)
        self.assertEqual(result['IDF1'], 1.0)


if __name__ == '__main__':
    unittest.main()
