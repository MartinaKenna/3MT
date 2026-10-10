import json
import tempfile
import unittest
from pathlib import Path

from annotations import load_annotations, visible_people
from agents.models import Observation


class AnnotationTests(unittest.TestCase):
    def test_visibility_including_partial_and_offscreen_boxes(self):
        boxes = [(10, 10, 30, 30), (-1, -1, -1, -1), (2000, 0, 2100, 100),
                 (-10, 0, 20, 20), (10, 10, 10, 30), (0, 1080, 20, 1100)]
        observations = [Observation("frame", i, 1, b) for i, b in enumerate(boxes)]
        self.assertEqual(visible_people(observations, 1), {0, 3})
        self.assertEqual(visible_people(observations, 2), set())

    def test_real_sample_and_camera_numbering(self):
        path = Path(__file__).resolve().parents[1] / "data" / "00000000.json"
        observations = load_annotations(path)
        item = next(o for o in observations if o.person_id == 122 and o.camera_id == 1)
        self.assertEqual(item.bbox, (1510, 139, 1561, 299))
        self.assertEqual(item.frame_id, "00000000")
        self.assertIn(122, visible_people(observations, 1) & visible_people(observations, 2))

    def test_invalid_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.json"
            cases = [{}, [{"personID": 1}], [{"personID": True, "views": []}],
                     [{"personID": 1, "views": []}, {"personID": 1, "views": []}],
                     [{"personID": 1, "views": [{"viewNum": 7}]}]]
            for payload in cases:
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_annotations(path)
            path.write_text("not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_annotations(path)

    def test_empty_frame_and_invalid_configuration(self):
        self.assertEqual(visible_people([], 1), set())
        with self.assertRaises(ValueError):
            visible_people([], 0)
        with self.assertRaises(ValueError):
            visible_people([], 1, width=0)


if __name__ == "__main__":
    unittest.main()
