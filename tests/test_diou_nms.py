import unittest
try:
    import numpy as np
    from crowd_detection.nms_sweep import diou_nms, box_iou_np
except ModuleNotFoundError:
    raise unittest.SkipTest('Optional detection dependencies required')


class DIoUNMSTests(unittest.TestCase):
    def test_keeps_distinct_side_by_side_boxes_that_plain_iou_would_suppress(self):
        """Two heavily-overlapping boxes with well-separated centers (side-by-side people)
        should both survive at an IoU threshold that a plain-IoU criterion would merge."""
        boxes = np.array([[0., 0., 100., 100.], [24., 0., 124., 100.]])
        scores = np.array([0.9, 0.8])
        self.assertGreater(box_iou_np(boxes[:1], boxes[1:])[0, 0], 0.6)
        kept_boxes, kept_scores = diou_nms(boxes, scores, iou_thres=0.6, beta=1.0)
        self.assertEqual(len(kept_boxes), 2)

    def test_suppresses_near_duplicate_boxes_of_the_same_person(self):
        """Two boxes with a nearly identical center (duplicate detections) should still merge."""
        boxes = np.array([[0., 0., 100., 100.], [2., 2., 102., 102.]])
        scores = np.array([0.9, 0.8])
        kept_boxes, kept_scores = diou_nms(boxes, scores, iou_thres=0.6, beta=1.0)
        self.assertEqual(len(kept_boxes), 1)

    def test_empty_and_single_box(self):
        empty = np.zeros((0, 4))
        kept_boxes, kept_scores = diou_nms(empty, np.zeros(0), iou_thres=0.6)
        self.assertEqual(len(kept_boxes), 0)
        one = np.array([[0., 0., 10., 10.]])
        kept_boxes, kept_scores = diou_nms(one, np.array([0.5]), iou_thres=0.6)
        self.assertEqual(len(kept_boxes), 1)


if __name__ == '__main__':
    unittest.main()
