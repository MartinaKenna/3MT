"""Synthetic, offline tests for appearance_scoring.py. No real OSNet weights or images."""
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from reid.appearance import AppearanceSubsequenceScorer, ZScoreFusedScorer, compute_camera_bias
from agents.models import LocalTrack, TrackSample


class FakeAppearanceEncoder:
    """Returns a fixed per-image vector plus a per-camera bias baked into the filename."""

    def __init__(self, vectors: dict[str, np.ndarray]):
        self.vectors = vectors
        self.calls = 0

    def encode(self, image: Path, detections):
        self.calls += 1
        vector = self.vectors[image.name]
        return np.tile(vector, (len(detections), 1)).astype(np.float32)


def make_track(camera, local_id, frame_ids, embedding=None):
    samples = tuple(TrackSample(frame_id, float(i), (0., 0., 10., 10.)) for i, frame_id in enumerate(frame_ids))
    return LocalTrack(camera, local_id, 0., float(len(frame_ids)), embedding, samples)


class AppearanceScoringTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        for camera in (1, 2):
            (self.root / f'images/C{camera}').mkdir(parents=True)

    def touch(self, camera, frame_id):
        (self.root / f'images/C{camera}/{frame_id}.png').touch()

    def test_score_is_none_without_matching_images(self):
        encoder = FakeAppearanceEncoder({})
        scorer = AppearanceSubsequenceScorer(encoder, self.root)
        a = make_track(1, 1, ['00000000'])
        b = make_track(2, 1, ['00000000'])
        self.assertIsNone(scorer.score(a, b))

    def test_identical_underlying_identity_scores_near_one_without_camera_bias(self):
        base = np.array([1., 0., 0.])
        self.touch(1, '00000000'); self.touch(2, '00000000')
        encoder = FakeAppearanceEncoder({'00000000.png': base})
        scorer = AppearanceSubsequenceScorer(encoder, self.root)
        a = make_track(1, 1, ['00000000'])
        b = make_track(2, 1, ['00000000'])
        self.assertAlmostEqual(scorer.score(a, b), 1.0, places=5)

    def test_camera_bias_centering_recovers_signal_hidden_by_systematic_camera_shift(self):
        # Same underlying identity direction in both cameras, but each camera's raw
        # embedding is dominated by a large camera-specific offset (like a real color/
        # exposure bias) that swamps the identity signal until centered. Several
        # filler tracks per camera (near-pure bias, like averaging over many people)
        # let compute_camera_bias estimate the bias without just echoing track_a/track_b
        # back at themselves.
        identity_a = np.array([1., 0.1, 0.])
        identity_b = np.array([1., -0.1, 0.])  # same person, slightly different pose/crop
        camera1_bias, camera2_bias = np.array([0., 5., 0.]), np.array([0., -5., 0.])
        vectors = {'a0.png': identity_a + camera1_bias, 'b0.png': identity_b + camera2_bias}
        self.touch(1, 'a0'); self.touch(2, 'b0')
        fillers = []
        for i in range(4):
            name = f'filler{i}'
            self.touch(1, f'{name}1'); self.touch(2, f'{name}2')
            vectors[f'{name}1.png'] = camera1_bias
            vectors[f'{name}2.png'] = camera2_bias
            fillers.append(make_track(1, 10 + i, [f'{name}1']))
            fillers.append(make_track(2, 10 + i, [f'{name}2']))
        encoder = FakeAppearanceEncoder(vectors)
        track_a = make_track(1, 1, ['a0'])
        track_b = make_track(2, 1, ['b0'])

        raw_scorer = AppearanceSubsequenceScorer(encoder, self.root)
        raw_score = raw_scorer.score(track_a, track_b)

        bias = compute_camera_bias([track_a, track_b, *fillers], encoder, self.root)
        centered_scorer = AppearanceSubsequenceScorer(encoder, self.root, camera_bias=bias)
        centered_score = centered_scorer.score(track_a, track_b)

        self.assertLess(raw_score, centered_score)
        self.assertGreater(centered_score, 0.9)

    def test_compute_camera_bias_averages_only_within_each_camera(self):
        self.touch(1, 'x'); self.touch(1, 'y'); self.touch(2, 'z')
        encoder = FakeAppearanceEncoder({'x.png': np.array([2., 0.]), 'y.png': np.array([0., 2.]),
                                          'z.png': np.array([10., 10.])})
        t1a = make_track(1, 1, ['x'])
        t1b = make_track(1, 2, ['y'])
        t2 = make_track(2, 1, ['z'])
        bias = compute_camera_bias([t1a, t1b, t2], encoder, self.root)
        np.testing.assert_allclose(bias[1], [1., 1.])
        np.testing.assert_allclose(bias[2], [10., 10.])

    def test_zscore_fusion_requires_calibration_and_at_least_two_scorers(self):
        encoder = FakeAppearanceEncoder({})
        scorer = AppearanceSubsequenceScorer(encoder, self.root)
        with self.assertRaises(ValueError):
            ZScoreFusedScorer([scorer])
        fused = ZScoreFusedScorer([scorer, scorer])
        with self.assertRaises(RuntimeError):
            fused.score(make_track(1, 1, ['x']), make_track(2, 1, ['z']))

    def test_zscore_fusion_normalizes_incompatible_scales_before_combining(self):
        class ConstantScorer:
            name = 'constant'
            def __init__(self, value_by_pair, default=None):
                self.value_by_pair, self.default, self.calls = value_by_pair, default, 0
            def score(self, first, second):
                self.calls += 1
                return self.value_by_pair.get((first.key, second.key), self.default)

        cam1 = [make_track(1, i, ['f']) for i in (1, 2, 3)]
        cam2 = [make_track(2, i, ['f']) for i in (1, 2, 3)]
        # scorer_a lives on a tiny scale (0.60-0.62), scorer_b on a large one (10-50);
        # the "same person" pair is only distinguishable via scorer_a's relative shift.
        same_pair = (cam1[0].key, cam2[0].key)
        scorer_a = ConstantScorer({same_pair: 0.62}, default=0.60)
        scorer_b = ConstantScorer({}, default=30.0)
        fused = ZScoreFusedScorer([scorer_a, scorer_b], combine='mean')
        fused.calibrate(cam1 + cam2)
        same_score = fused.score(cam1[0], cam2[0])
        other_score = fused.score(cam1[1], cam2[1])
        self.assertGreater(same_score, other_score)
        for value in (same_score, other_score):
            self.assertGreaterEqual(value, 0.)
            self.assertLessEqual(value, 1.)


if __name__ == '__main__':
    unittest.main()
