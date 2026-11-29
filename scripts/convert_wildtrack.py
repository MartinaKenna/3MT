"""Convert the annotated part of the Wildtrack videos to the threemt.camera.source camera format.

The Wildtrack gt annotates 2 frames per second of the first 200 s, on frames undistorted with the camera calibrations.
The video frames are undistorted and kept at 10 fps, so that every 5th frame is annotated.
The annotated frames are split in time: tune before TEST_START, test from TEST_START.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import cv2

CAMERAS = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]
STEP = 6
OFFSETS = [-14, -14, 0, 3, -17, -18, -18]
FIRST, TEST_START, END = 5, 1700, 2000
SPLITS = {"tune": (FIRST, TEST_START), "test": (TEST_START, END)}


def parse_args():
    """Parse command line arguments."""
    parser = ArgumentParser()
    parser.add_argument("video_dir", type=Path, help="folder with the Wildtrack videos cam1.mp4 ... cam7.mp4")
    parser.add_argument("wildtrack_dir", type=Path, help="folder with the Wildtrack annotations and calibrations")
    parser.add_argument("output_dir", type=Path, help="where to write the tune and test splits, with one directory per camera")
    return parser.parse_args()


def convert_video(index, video_path, wildtrack_dir, output_dir):
    """Write the undistorted frames of one video to its camera directory of each split."""
    calibration = cv2.FileStorage(str(wildtrack_dir / "calibrations" / "intrinsic_original" / f"intr_{CAMERAS[index]}.xml"), cv2.FILE_STORAGE_READ)
    matrix, distortion = calibration.getNode("camera_matrix").mat(), calibration.getNode("distortion_coefficients").mat()

    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) / STEP
    for split, (start, end) in SPLITS.items():
        camera_dir = output_dir / split / video_path.stem
        (camera_dir / "frames").mkdir(parents=True)
        (camera_dir / "camera.json").write_text(json.dumps({"fps": fps, "num_frames": end - start}, indent=2))

    video_frame = 0
    while capture.grab():
        n, rest = divmod(video_frame - OFFSETS[index], STEP)
        if n >= END:
            break
        if rest == 0 and n >= FIRST:
            split, (start, _) = next((split, bounds) for split, bounds in SPLITS.items() if n < bounds[1])
            _, frame = capture.retrieve()
            path = output_dir / split / video_path.stem / "frames" / f"{n - start:06d}.jpg"
            cv2.imwrite(str(path), cv2.undistort(frame, matrix, distortion), [cv2.IMWRITE_JPEG_QUALITY, 95])
        video_frame += 1
    capture.release()


def convert_gt(wildtrack_dir, output_dir):
    """Write the gt boxes of each camera in each split."""
    lines = {(split, index): [] for split in SPLITS for index in range(len(CAMERAS))}
    for path in sorted((wildtrack_dir / "annotations_positions").glob("*.json")):
        n = int(path.stem)
        if not FIRST <= n < END:
            continue
        split, (start, _) = next((split, bounds) for split, bounds in SPLITS.items() if n < bounds[1])
        for person in json.loads(path.read_text()):
            for view in person["views"]:
                if view["xmin"] >= 0:
                    width, height = view["xmax"] - view["xmin"], view["ymax"] - view["ymin"]
                    lines[split, view["viewNum"]].append(f"{n - start},{person['personID']},{view['xmin']},{view['ymin']},{width},{height}")
    for (split, index), camera_lines in lines.items():
        (output_dir / split / f"cam{index + 1}" / "gt.txt").write_text("\n".join(camera_lines) + "\n")


if __name__ == "__main__":
    args = parse_args()

    for index in range(len(CAMERAS)):
        convert_video(index, args.video_dir / f"cam{index + 1}.mp4", args.wildtrack_dir, args.output_dir)
    convert_gt(args.wildtrack_dir, args.output_dir)
