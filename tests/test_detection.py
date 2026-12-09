import tempfile
import unittest
from pathlib import Path

from views.detection_view import camera_panel, write_report
from detection.detector import Detection, DetectorConfig
from detection.evaluation import evaluate, intersection_over_union
from agents.models import Observation


class DetectionEvaluationTests(unittest.TestCase):
    def test_iou_geometry_and_degenerate_boxes(self):
        self.assertEqual(intersection_over_union((0, 0, 10, 10), (0, 0, 10, 10)), 1)
        self.assertEqual(intersection_over_union((0, 0, 10, 10), (10, 0, 20, 10)), 0)
        self.assertAlmostEqual(intersection_over_union((0, 0, 10, 10), (5, 0, 15, 10)), 1/3)
        self.assertEqual(intersection_over_union((0, 0, 0, 0), (0, 0, 0, 0)), 0)

    def test_duplicate_predictions_cannot_match_same_person_twice(self):
        refs = [Observation('f', 42, 1, (0, 0, 10, 10)), Observation('f', 43, 1, (20, 20, 30, 30))]
        predictions = [Detection(1, (0, 0, 10, 10), 0.5), Detection(2, (0, 0, 10, 10), 0.9)]
        result = evaluate(predictions, refs)
        self.assertEqual([(m.detection_id, m.reference_id) for m in result.matches], [(2, 42)])
        self.assertEqual(result.unmatched_detection_ids, (1,))
        self.assertEqual(result.missed_reference_ids, (43,))
        self.assertEqual(result.precision, 0.5)
        self.assertEqual(result.recall, 0.5)

    def test_clipping_visibility_and_empty_cases(self):
        refs = [Observation('f', 1, 1, (-20, 0, 10, 10)), Observation('f', 2, 1, (-1, -1, -1, -1))]
        result = evaluate([Detection(1, (0, 0, 10, 10), 0.9)], refs)
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.missed_reference_ids, ())
        self.assertEqual(evaluate([], refs).recall, 0)
        self.assertIsNone(evaluate([], refs).precision)
        self.assertIsNone(evaluate([], []).recall)

    def test_threshold_controls_geometric_matches_and_validation(self):
        refs = [Observation('f', 1, 1, (0, 0, 10, 10))]
        predictions = [Detection(1, (0, 0, 5, 10), 0.9)]
        self.assertEqual(len(evaluate(predictions, refs, 0.5).matches), 1)
        self.assertEqual(len(evaluate(predictions, refs, 0.6).matches), 0)
        for value in (0, -1, 2, float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate([], [], value)
        with self.assertRaises(ValueError):
            DetectorConfig(confidence=1.1)
        with self.assertRaises(ValueError):
            DetectorConfig(image_size=0)
        with self.assertRaises(ValueError):
            DetectorConfig(augment=1)
        self.assertFalse(DetectorConfig().augment)
        self.assertTrue(DetectorConfig(augment=True).augment)

    def test_self_contained_report_with_independent_layers(self):
        image = Path(__file__).resolve().parents[1] / 'data/images/C1/00000000.png'
        refs = [Observation('f', 42, 1, (0, 0, 10, 10))]
        predictions = [Detection(1, (0, 0, 10, 10), 0.9)]
        panel = camera_panel(1, image, predictions, refs, evaluate(predictions, refs))
        self.assertIn('reference-layer', panel)
        self.assertIn('prediction-layer', panel)
        self.assertIn('data:image/png;base64,', panel)
        self.assertIn('P1 0.90', panel)
        self.assertIn('GT 42', panel)
        with tempfile.TemporaryDirectory() as directory:
            path = write_report(Path(directory)/'index.html', '<frame>', [panel],
                                dict(model='<model>', confidence=0.25, image_size=1280, device='cpu', evaluation_iou=0.5))
            content = path.read_text(encoding='utf-8')
            self.assertIn('&lt;frame&gt;', content)
            self.assertIn('&lt;model&gt;', content)
            self.assertNotIn('<script', content)
            self.assertIn('name="viewport"', content)


if __name__ == '__main__':
    unittest.main()
