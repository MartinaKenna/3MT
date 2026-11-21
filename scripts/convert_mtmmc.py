"""Convert an extracted MTMMC scene to the threemt.camera.source camera format.

Frames are copied.
"""

import configparser
from argparse import ArgumentParser
import json
import shutil
from pathlib import Path


def convert_camera(scene_info, camera_dir, output_dir):
    """Convert one MTMMC camera directory."""
    output_dir.mkdir(parents=True)
    shutil.copytree(camera_dir / "rgb", output_dir / "frames")
    shutil.copy(camera_dir / "gt" / "gt.txt", output_dir / "gt.txt")
    info = {
        "fps": int(scene_info["frameRate"]),
        "num_frames": int(scene_info["seqLength"]),
    }
    (output_dir / "camera.json").write_text(json.dumps(info, indent=2))


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("scene_dir", type=Path, help="extracted MTMMC scene, e.g. s01")
    parser.add_argument("output_dir", type=Path, help="where to write one directory per camera")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Read ini MTMMC configs
    parser = configparser.ConfigParser()
    parser.read(args.scene_dir / "seqinfo.ini")

    # Convert each camera
    for camera_dir in sorted(args.scene_dir.glob("c*")):
        convert_camera(parser["Sequence"], camera_dir, args.output_dir / camera_dir.name)
