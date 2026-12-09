"""Optional geometry tests; basic standard-library demos remain independent."""

import unittest

try:
    import numpy as np
    from geometry import GroundProjection, ground_position, inside_grid, project_box
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    raise unittest.SkipTest('Geometry tests require the optional detection environment')


class GeometryTests(unittest.TestCase):
    def test_grid_row_transition_and_units(self):
        self.assertEqual(ground_position(0), (-3, -9))
        np.testing.assert_allclose(ground_position(479), (8.975, -9))
        np.testing.assert_allclose(ground_position(480), (-3, -8.975))
        np.testing.assert_allclose(ground_position(480*1440-1), (8.975, 26.975))
        for invalid in (-1, 480*1440, 1.2):
            with self.assertRaises(ValueError):
                ground_position(invalid)

    def test_perspective_projection_and_inverse(self):
        projection = GroundProjection(np.array([[100, 0, 320], [0, 100, 240], [0, 1, 5]]))
        np.testing.assert_allclose(projection.to_image((2, 3)), (65, 67.5))
        np.testing.assert_allclose(projection.to_ground((65, 67.5)), (2, 3))
        with self.assertRaises(ValueError):
            projection.to_image((0, -6))
        with self.assertRaises(ValueError):
            projection.to_ground((0, 100))
        with self.assertRaises(ValueError):
            projection.to_ground((0, 101))

    def test_reject_singular_and_nonfinite_geometry(self):
        for matrix in (np.zeros((3, 3)), np.full((3, 3), np.nan), np.eye(2)):
            with self.assertRaises(ValueError):
                GroundProjection(matrix)
        with self.assertRaises(ValueError):
            GroundProjection(np.eye(3)).to_ground((float('nan'), 0))

    def test_border_exclusion_and_outside_grid_retention(self):
        projection = GroundProjection(np.diag([100, 100, 1]))
        row = project_box(projection, (300, 100, 400, 500))
        self.assertEqual(row['status'], 'inside-grid')
        self.assertEqual(row['ground'], (3.5, 5))
        for box in ((0, 100, 400, 500), (300, 100, 1920, 500), (300, 100, 400, 1080)):
            self.assertIsNone(project_box(projection, box)['ground'])
        row = project_box(projection, (1300, 100, 1400, 500))
        self.assertEqual(row['status'], 'outside-grid')
        self.assertEqual(row['ground'], (13.5, 5))
        self.assertFalse(inside_grid(row['ground']))

    def test_calibration_translation_centimeters_to_meters(self):
        import tempfile
        from pathlib import Path
        try:
            import cv2
        except ModuleNotFoundError:
            self.skipTest('OpenCV is required for calibration loading')
        from geometry import load_calibration
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            intrinsic = '<opencv_storage><camera_matrix><data>100 0 0 0 100 0 0 0 1</data></camera_matrix><distortion_coefficients><data>0 0 0 0 0</data></distortion_coefficients></opencv_storage>'
            (folder/'intr_CVLab1.xml').write_text(intrinsic)
            (folder/'extr_CVLab1.xml').write_text('<opencv_storage><rvec>0 0 0</rvec><tvec>0 0 500</tvec></opencv_storage>')
            np.testing.assert_allclose(load_calibration(folder, 1).to_image((2, 3)), (40, 60))
            (folder/'intr_CVLab1.xml').write_text(intrinsic.replace('0 0 0 0 0', '1 0 0 0 0'))
            with self.assertRaises(ValueError):
                load_calibration(folder, 1)

    def test_official_idiap_camera_filename_mapping(self):
        import tempfile
        from pathlib import Path
        try:
            import cv2
        except ModuleNotFoundError:
            self.skipTest('OpenCV is required for calibration loading')
        from geometry import load_calibration
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            intrinsic_dir, extrinsic_dir = root/'intrinsic_zero', root/'extrinsic'
            intrinsic_dir.mkdir(); extrinsic_dir.mkdir()
            (intrinsic_dir/'intr_IDIAP3.xml').write_text(
                '<opencv_storage><camera_matrix><data>100 0 0 0 100 0 0 0 1</data>'
                '</camera_matrix><distortion_coefficients><data>0 0 0 0 0</data>'
                '</distortion_coefficients></opencv_storage>')
            (extrinsic_dir/'extr_IDIAP3.xml').write_text(
                '<opencv_storage><rvec>0 0 0</rvec><tvec>0 0 500</tvec></opencv_storage>')
            np.testing.assert_allclose(load_calibration(root, 7).to_image((2, 3)), (40, 60))
