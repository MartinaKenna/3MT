"""Regression tests for incompatible cohorts and comparable NMS candidates."""
import unittest
import numpy as np
from crowd_detection.evaluate_crowd_pilot import same_evaluation_cohort


class CohortTests(unittest.TestCase):
    def test_rejects_different_images_and_annotation_counts(self):
        base=[dict(id='a',gt=2,pairs=1)]
        self.assertTrue(same_evaluation_cohort(base,base))
        self.assertFalse(same_evaluation_cohort(base,[dict(id='b',gt=2,pairs=1)]))
        self.assertFalse(same_evaluation_cohort(base,[dict(id='a',gt=3,pairs=1)]))

    def test_shared_candidates_show_expected_nms_difference(self):
        try:
            from crowd_detection.benchmark_nms import suppress
        except ModuleNotFoundError:
            self.skipTest('Optional detection dependencies required')
        # IoU .704 > baseline .7; DIoU .691 > DIoU .6: both suppress duplicates.
        row=dict(id='a',boxes=np.array([[0,0,100,100],[17,0,117,100]],dtype=np.float32),
                 scores=np.array([.9,.8],dtype=np.float32),full=[],visible=[],ignore=[],image_size=640)
        for method in ('baseline','diou'):
            result,timing=suppress([row],method)
            self.assertEqual(len(result[0]['predictions']),1)
            self.assertEqual(len(timing),1)
            self.assertGreaterEqual(timing[0],0)
