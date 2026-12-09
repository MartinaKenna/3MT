"""Ground-plane projection for undistorted WILDTRACK images (optional NumPy/OpenCV)."""

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def ground_position(position_id: int) -> tuple[float, float]:
    """Decode the archive README's X-first grid; return meters, not centimeters."""
    if type(position_id) is not int or not 0 <= position_id < 480 * 1440:
        raise ValueError('position_id must be an integer within the WILDTRACK grid')
    return -3 + 0.025 * (position_id % 480), -9 + 0.025 * (position_id // 480)


def inside_grid(point: tuple[float, float]) -> bool:
    return -3 <= point[0] < 9 and -9 <= point[1] < 27


@dataclass(frozen=True)
class GroundProjection:
    """H maps world-plane meters to pixels; its last row is camera depth."""

    homography: np.ndarray

    def __post_init__(self) -> None:
        matrix = np.array(self.homography, dtype=float, copy=True)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
            raise ValueError('Ground homography must be finite and invertible')
        matrix.setflags(write=False)
        object.__setattr__(self, 'homography', matrix)

    def to_image(self, point: tuple[float, float]) -> tuple[float, float]:
        pixel = self.homography @ np.array([*point, 1.0])
        if not np.isfinite(pixel).all() or pixel[2] <= 1e-9:
            raise ValueError('Ground point is on or behind the camera plane')
        return tuple(map(float, pixel[:2] / pixel[2]))

    def to_ground(self, pixel: tuple[float, float]) -> tuple[float, float]:
        world = np.linalg.solve(self.homography, [*pixel, 1.0])
        if not np.isfinite(world).all() or world[2] <= 1e-9:
            raise ValueError('Ray has no finite forward intersection with the ground')
        return tuple(map(float, world[:2] / world[2]))


def load_calibration(folder: Path, camera: int) -> GroundProjection:
    import cv2

    # TrackTacular's official archive stores intrinsic and extrinsic files in
    # separate subfolders; the earlier project sample stores them side by side.
    intrinsic_folder = folder / 'intrinsic_zero' if (folder / 'intrinsic_zero').is_dir() else folder
    extrinsic_folder = folder / 'extrinsic' if (folder / 'extrinsic').is_dir() else folder
    if type(camera) is not int or not 1 <= camera <= 7:
        raise ValueError('WILDTRACK camera id must be between 1 and 7')
    camera_name = f'CVLab{camera}' if camera <= 4 else f'IDIAP{camera - 4}'
    intrinsic = ET.parse(intrinsic_folder / f'intr_{camera_name}.xml').getroot()
    extrinsic = ET.parse(extrinsic_folder / f'extr_{camera_name}.xml').getroot()
    matrix = np.fromstring(intrinsic.findtext('camera_matrix/data'), sep=' ').reshape(3, 3)
    distortion = np.fromstring(intrinsic.findtext('distortion_coefficients/data'), sep=' ')
    if distortion.size == 0 or not np.allclose(distortion, 0):
        raise ValueError('Use intrinsic_zero calibration with the undistorted dataset images')
    rotation, _ = cv2.Rodrigues(np.fromstring(extrinsic.findtext('rvec'), sep=' '))
    translation = np.fromstring(extrinsic.findtext('tvec'), sep=' ') / 100
    return GroundProjection(matrix @ np.column_stack((rotation[:, :2], translation)))


def project_box(projection: GroundProjection, box: tuple[float, ...],
                width: int = 1920, height: int = 1080, margin: float = 2) -> dict:
    """Bottom-center is only a footpoint heuristic; border boxes are withheld."""
    x1, y1, x2, y2 = box
    pixel = ((x1 + x2) / 2, y2)
    result = dict(pixel=pixel, ground=None, status='border-truncated')
    if not np.isfinite(box).all() or x2 <= x1 or y2 <= y1:
        raise ValueError('Box must have finite coordinates and positive area')
    if x1 <= margin or x2 >= width - margin or y2 >= height - margin:
        return result
    try:
        ground = projection.to_ground(pixel)
    except ValueError:
        return dict(result, status='invalid-ground-ray')
    return dict(result, ground=ground, status='inside-grid' if inside_grid(ground) else 'outside-grid')
