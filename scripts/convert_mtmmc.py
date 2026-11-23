"""Convert an extracted MTMMC scene to the threemt.camera.source camera format.

Frames are copied.
Each camera is split in time: the first frames go to output_dir/train and the last ones to
output_dir/test, renumbered from 0. Train the models on train only, and run the system on test.
"""

import configparser
from argparse import ArgumentParser
import json
import shutil
from pathlib import Path


def write_camera(camera_dir, output_dir, fps, first, last, gt_lines):
    """Write frames first..last-1 of a camera as a camera dir, renumbered from 0."""
    (output_dir / "frames").mkdir(parents=True)
    for frame_idx in range(first, last):
        shutil.copy(camera_dir / "rgb" / f"{frame_idx:06d}.jpg", output_dir / "frames" / f"{frame_idx - first:06d}.jpg")
    gt = []
    for line in gt_lines:
        frame, rest = line.split(",", 1)
        if first <= int(frame) < last:
            gt.append(f"{int(frame) - first:04d},{rest}")
    (output_dir / "gt.txt").write_text("\n".join(gt))
    info = {
        "fps": fps,
        "num_frames": last - first,
    }
    (output_dir / "camera.json").write_text(json.dumps(info, indent=2))


def convert_camera(scene_info, camera_dir, output_dir, max_seconds, test_fraction):
    """Convert one MTMMC camera directory into a train and a test camera dir.

    The first frames go to train and the last ones to test.
    """
    fps = int(scene_info["frameRate"])
    num_frames = int(min(int(scene_info["seqLength"]), max_seconds * fps))
    first_test = int(num_frames * (1 - test_fraction))
    gt_lines = (camera_dir / "gt" / "gt.txt").read_text().splitlines()
    write_camera(camera_dir, output_dir / "train" / camera_dir.name, fps, 0, first_test, gt_lines)
    write_camera(camera_dir, output_dir / "test" / camera_dir.name, fps, first_test, num_frames, gt_lines)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("scene_dir", type=Path, help="extracted MTMMC scene, e.g. s01")
    parser.add_argument("output_dir", type=Path, help="where to write the train and test dirs, each with one directory per camera")
    parser.add_argument("--max-seconds", type=float, default=float("inf"), help="stop converting after this many seconds (default: whole scene)")
    parser.add_argument("--test-fraction", type=float, default=0.5, help="last fraction of each camera held out as the test set")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Read ini MTMMC configs
    parser = configparser.ConfigParser()
    parser.read(args.scene_dir / "seqinfo.ini")

    # Convert each camera
    for camera_dir in sorted(args.scene_dir.glob("c*")):
        convert_camera(parser["Sequence"], camera_dir, args.output_dir, args.max_seconds, args.test_fraction)
