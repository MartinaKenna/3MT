"""Convert the official Wildtrack extracted-frame distribution to the threemt.camera.source camera format.

This project's own copy of the Wildtrack data (data/wildtrack_tracktacular_dev/) was retrieved
directly from the official EPFL archive (frames & annotations zip), not from the raw per-camera
GoPro videos. The raw videos (cam1.mp4 ... cam7.mp4) that convert_wildtrack.py decodes at 10fps
are hosted on individual Google Drive links and are not available to this project. This script
instead uses the official pre-extracted, already-undistorted 2fps frame subset (400 frames per
camera) directly, which matches this project's own EVAL_FPS=2 setting in .env.wildtrack exactly,
at the cost of not providing Francesco's intermediate 10fps tracking-only frames between
annotated instants. See docs/research_log.md for the measured discussion of this limitation.
"""

import json
import shutil
from argparse import ArgumentParser
from pathlib import Path

CAMERAS = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]
FIRST, TEST_START, END = 5, 1700, 2000
STEP = 5  # the official distribution's own frame numbering already advances by 5 between annotated instants
SPLITS = {"tune": (FIRST, TEST_START), "test": (TEST_START, END)}
FPS = 2.0


def parse_args():
    """Parse command line arguments."""
    parser = ArgumentParser()
    parser.add_argument("frames_dir", type=Path, help="folder with Image_subsets/C1..C7 and annotations_positions (official Wildtrack frames&annotations distribution)")
    parser.add_argument("output_dir", type=Path, help="where to write the tune and test splits, with one directory per camera")
    return parser.parse_args()


def convert_images(frames_dir, output_dir):
    """Copy the official per-camera frames into each split's camera directory."""
    for index in range(len(CAMERAS)):
        source_dir = frames_dir / "Image_subsets" / f"C{index + 1}"
        frame_paths = {int(path.stem): path for path in source_dir.glob("*.png")}
        for split, (start, end) in SPLITS.items():
            camera_dir = output_dir / split / f"cam{index + 1}"
            (camera_dir / "frames").mkdir(parents=True)
            frame_ns = sorted(n for n in frame_paths if start <= n < end)
            for n in frame_ns:
                # FrameSource requires 0-indexed, contiguous filenames; the source numbering is strided by STEP
                shutil.copy(frame_paths[n], camera_dir / "frames" / f"{(n - start) // STEP:06d}.jpg")
            (camera_dir / "camera.json").write_text(json.dumps({"fps": FPS, "num_frames": len(frame_ns)}, indent=2))


def convert_gt(frames_dir, output_dir):
    """Write the gt boxes of each camera in each split."""
    lines = {(split, index): [] for split in SPLITS for index in range(len(CAMERAS))}
    for path in sorted((frames_dir / "annotations_positions").glob("*.json")):
        n = int(path.stem)
        if not FIRST <= n < END:
            continue
        split, (start, _) = next((split, bounds) for split, bounds in SPLITS.items() if n < bounds[1])
        for person in json.loads(path.read_text()):
            for view in person["views"]:
                if view["xmin"] >= 0:
                    width, height = view["xmax"] - view["xmin"], view["ymax"] - view["ymin"]
                    lines[split, view["viewNum"]].append(f"{(n - start) // STEP},{person['personID']},{view['xmin']},{view['ymin']},{width},{height}")
    for (split, index), camera_lines in lines.items():
        (output_dir / split / f"cam{index + 1}" / "gt.txt").write_text("\n".join(camera_lines) + "\n")


if __name__ == "__main__":
    args = parse_args()
    convert_images(args.frames_dir, args.output_dir)
    convert_gt(args.frames_dir, args.output_dir)
