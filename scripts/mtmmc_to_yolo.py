"""Convert a common-format MTMMC dataset to the format read by YOLO.

Symlink the frames.
"""

from argparse import ArgumentParser
from pathlib import Path

import cv2

from threemt.camera.source import FrameSource


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("dataset_dir", type=Path, help="common format dataset")
    parser.add_argument("output_dir", type=Path, help="where to write the YOLO dataset")
    parser.add_argument("--stride", type=int, default=5, help="keep one frame every this many")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="last fraction of each camera used for val")
    return parser.parse_args()


def write_label(path, boxes, width, height):
    """Write one label file."""
    lines = []
    for _, (x1, y1, x2, y2) in boxes:
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
        # Drop degenerate boxes
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True)
        (output_dir / "labels" / split).mkdir(parents=True)

    for camera_dir in sorted(dataset_dir.glob("c*")):
        source = FrameSource(camera_dir)
        first_val = int(source.num_frames * (1 - args.val_fraction))
        height, width = cv2.imread(str(camera_dir / "frames" / "000000.jpg")).shape[:2]
        for idx in range(0, source.num_frames, args.stride):
            split = "train" if idx < first_val else "val"
            name = f"{camera_dir.name}_{idx:06d}"
            (output_dir / "images" / split / f"{name}.jpg").symlink_to(camera_dir / "frames" / f"{idx:06d}.jpg")
            write_label(output_dir / "labels" / split / f"{name}.txt", source.gt[idx], width, height)

    (output_dir / "data.yaml").write_text(
        f"path: {output_dir}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n"
    )
