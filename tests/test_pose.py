import unittest

try:
    from pose_experiment import ankle_point, nearest_audit
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    raise unittest.SkipTest('Pose analysis requires optional NumPy')


class PoseTests(unittest.TestCase):
    def test_require_two_confident_in_image_ankles(self):
        points = [[0., 0., 0.] for _ in range(17)]
        points[15], points[16] = [100., 200., .8], [120., 220., .9]
        self.assertEqual(ankle_point(points), (110., 210.))
        points[16][2] = .49
        self.assertIsNone(ankle_point(points))
        points[16] = [1920., 220., .9]
        self.assertIsNone(ankle_point(points))

    def test_nonfinite_keypoints_rejected(self):
        points = [[10., 10., .9] for _ in range(17)]
        points[15][0] = float('nan')
        with self.assertRaises(ValueError):
            ankle_point(points)

    def test_nearest_uses_geometry_not_reference_identity(self):
        def detection(i, x, identity):
            return dict(detection_id=i, ground=(x, 0), evaluation_reference_id=identity)
        frame = dict(cameras=[dict(detections=[detection(1, 0, 42)]),
                               dict(detections=[detection(1, .3, 99), detection(2, .5, 42)])])
        self.assertEqual(nearest_audit([frame])['wrong'], 1)
        self.assertEqual(nearest_audit([frame], .2)['abstained'], 1)
        frame['cameras'][1]['detections'][0]['evaluation_reference_id'] = None
        self.assertEqual(nearest_audit([frame])['unknown'], 1)
