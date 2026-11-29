"""Convert the EPFL multi-camera pedestrian sequences to the threemt.camera.source camera format.

The EPFL gt gives the ground plane grid cell of each person every 25 frames, not boxes.
The boxes are projected from the gt: the foot point is the cell centre on the ground,
the head point is 1.75 m above it, and the box width is a fraction of its height.
"""

import json
import re
import xml.etree.ElementTree as ET
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np

SEQUENCES = {
    "lab6p": ("gt_lab_6p.txt", "6p", "calibration-6p.txt", (56, 56), (0, 0), (358, 360), 1),
    "passageway1": ("gt_passageway1.txt", "passageway1", "calibration-passageway.txt", (40, 99), (0, 38.48), (155, 381), 2),
    "terrace1": ("gt_terrace1.txt", "terrace1", "tsai/terrace-tsai-c{}.xml", (30, 44), (-500, -1500), (7500, 11000), 2),
}
CAMERAS = 4
HEAD_HEIGHT = 1750
BOX_WIDTH = 0.4
MIN_VISIBLE = 0.5
TEST_FRACTION = 0.15


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    return parser.parse_args()


def load_homographies(path):
    """Return the ground homography and either the head homography or the head line height."""
    cameras = []
    for block in re.split(r"#\s*Camera \d+", path.read_text())[1:]:
        parts = re.split(r"#\s*(Ground plane homography|Head plane homography|Head plane height in camera view)", block)
        values = {}
        for name, text in zip(parts[1::2], parts[2::2]):
            numbers = [float(v) for line in text.splitlines() if line.strip() and not line.startswith("#") for v in line.split()]
            values[name] = np.array(numbers).reshape(3, 3) if len(numbers) == 9 else numbers[0]
        cameras.append(values)
    return cameras


def homography_projector(camera, image_height, scale):
    """Return a function mapping a top view point to the foot and head points in the video frame."""
    to_image = lambda h, p: (lambda q: q[:2] / q[2])(np.linalg.inv(h) @ np.array([p[0], p[1], 1.0])) / scale

    def project(point):
        foot = to_image(camera["Ground plane homography"], point)
        if "Head plane homography" in camera:
            head = to_image(camera["Head plane homography"], point)
        else:
            # The camera is at head height: the head plane projects to a line at this % of the image height
            head = np.array([foot[0], camera["Head plane height in camera view"] / 100 * image_height])
        return foot, head
    return project


def tsai_projector(path, scale):
    """Return a function mapping a top view point to the foot and head points."""
    root = ET.parse(path).getroot()
    c = {k: float(v) for tag in ("Geometry", "Intrinsic", "Extrinsic") for k, v in root.find(tag).attrib.items()}
    sa, ca, sb, cb, sg, cg = (f(c[k]) for k in ("rx", "ry", "rz") for f in (np.sin, np.cos))
    rotation = np.array([
        [cb * cg, cg * sa * sb - ca * sg, sa * sg + ca * cg * sb],
        [cb * sg, sa * sb * sg + ca * cg, ca * sb * sg - cg * sa],
        [-sb, cb * sa, ca * cb],
    ])
    translation = np.array([c["tx"], c["ty"], c["tz"]])

    def to_image(world):
        x, y, z = rotation @ world + translation
        undistorted = c["focal"] * np.array([x, y]) / z
        # Radial distortion: solve r_u = r_d (1 + kappa1 r_d^2) for r_d by fixed point iteration
        r_u = np.linalg.norm(undistorted)
        r_d = r_u
        for _ in range(50):
            r_d = r_u / (1 + c["kappa1"] * r_d ** 2)
        distorted = undistorted * r_d / r_u
        return np.array([distorted[0] * c["sx"] / c["dpx"] + c["cx"], distorted[1] / c["dpy"] + c["cy"]]) / scale

    return lambda point: (to_image(np.array([point[0], point[1], 0.0])), to_image(np.array([point[0], point[1], HEAD_HEIGHT])))


def box(foot, head, width, height):
    """Return the visible box (x, y, w, h) of a person, or None if mostly outside the image."""
    box_height = abs(foot[1] - head[1])
    box_width = BOX_WIDTH * box_height
    x1, x2 = (foot[0] + head[0]) / 2 - box_width / 2, (foot[0] + head[0]) / 2 + box_width / 2
    y1, y2 = min(foot[1], head[1]), max(foot[1], head[1])
    cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
    if cx2 <= cx1 or cy2 <= cy1 or (cx2 - cx1) * (cy2 - cy1) < MIN_VISIBLE * box_width * box_height:
        return None
    return cx1, cy1, cx2 - cx1, cy2 - cy1


def convert_sequence(index, name, raw_dir, output_dir):
    """Write the frames and projected gt of every camera of a sequence, split in time."""
    gt_file, video, calibration, (grid_w, grid_h), (origin_x, origin_y), (top_w, top_h), scale = SEQUENCES[name]
    lines = (raw_dir / gt_file).read_text().split("\n")
    _, _, _, _, step, first, last = (int(v) for v in lines[1].split())
    rows = [[int(v) for v in line.split()] for line in lines[2:] if line.strip()]

    # Splits start on annotated frames
    test_start = first + round((1 - TEST_FRACTION) * (last - first) / step) * step
    capture = cv2.VideoCapture(str(raw_dir / f"{video}-c0.avi"))
    num_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    splits = {"tune": (first % step, test_start), "test": (test_start, num_frames)}

    if name == "terrace1":
        projectors = [tsai_projector(raw_dir / calibration.format(k), scale) for k in range(CAMERAS)]
    else:
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        projectors = [homography_projector(camera, height, scale) for camera in load_homographies(raw_dir / calibration)]

    for k in range(CAMERAS):
        capture = cv2.VideoCapture(str(raw_dir / f"{video}-c{k}.avi"))
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        gt_lines = {split: [] for split in splits}
        for split, (start, end) in splits.items():
            camera_dir = output_dir / name / split / f"{name}_c{k}"
            (camera_dir / "frames").mkdir(parents=True)
            (camera_dir / "camera.json").write_text(json.dumps({"fps": fps, "num_frames": end - start}, indent=2))

        frame = 0
        while frame < num_frames and capture.grab():
            for split, (start, end) in splits.items():
                if not start <= frame < end:
                    continue
                _, image = capture.retrieve()
                cv2.imwrite(str(output_dir / name / split / f"{name}_c{k}" / "frames" / f"{frame - start:06d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if frame < len(rows) and (frame - first) % step == 0 and first <= frame <= last:
                    for person, cell in enumerate(rows[frame]):
                        if cell < 0:
                            continue
                        point = ((cell % grid_w + 0.5) * top_w / grid_w + origin_x, (cell // grid_w + 0.5) * top_h / grid_h + origin_y)
                        visible = box(*projectors[k](point), width, height)
                        if visible is not None:
                            gt_lines[split].append(f"{frame - start},{index * 100 + person + 1},{visible[0]:.1f},{visible[1]:.1f},{visible[2]:.1f},{visible[3]:.1f}")
            frame += 1
        for split in splits:
            (output_dir / name / split / f"{name}_c{k}" / "gt.txt").write_text("\n".join(gt_lines[split]) + "\n")


if __name__ == "__main__":
    args = parse_args()
    for index, name in enumerate(SEQUENCES):
        convert_sequence(index, name, args.raw_dir, args.output_dir)
