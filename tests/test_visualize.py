import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

from demos.visualize import COMMON_COLOR, SINGLE_COLOR, NS, create_visualization

ROOT = Path(__file__).resolve().parents[1]


class VisualizationTests(unittest.TestCase):
    def render(self, directory, person=None):
        output = Path(directory) / 'view.svg'
        create_visualization(ROOT / 'data/00000000.json', ROOT / 'data/images', output, person_id=person)
        return ET.parse(output).getroot()

    def test_real_frame_counts_colors_and_embedded_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.render(directory)
            boxes = [e for e in root.iter(f'{{{NS}}}rect') if 'data-person' in e.attrib]
            self.assertEqual(len(boxes), 60)
            self.assertEqual(sum(b.get('stroke') == COMMON_COLOR for b in boxes), 54)
            self.assertEqual(sum(b.get('stroke') == SINGLE_COLOR for b in boxes), 6)
            images = list(root.iter(f'{{{NS}}}image'))
            self.assertEqual(len(images), 2)
            self.assertTrue(all(e.get('href').startswith('data:image/png;base64,') for e in images))
            for box in boxes:
                self.assertLessEqual(float(box.get('x')) + float(box.get('width')), 1920)
                self.assertLessEqual(float(box.get('y')) + float(box.get('height')), 1080)

    def test_person_filter_and_absent_person(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.render(directory, 122)
            boxes = [e for e in root.iter(f'{{{NS}}}rect') if 'data-person' in e.attrib]
            self.assertEqual([b.get('data-person') for b in boxes], ['122', '122'])
            with self.assertRaisesRegex(ValueError, 'not visible'):
                self.render(directory, 999999)


if __name__ == '__main__':
    unittest.main()
