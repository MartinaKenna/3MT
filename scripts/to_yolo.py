"""Convert common-format datasets to the format read by YOLO."""

from argparse import ArgumentParser
from pathlib import Path

import cv2

from fit_calibration import num_calib_frames
from threemt.camera.source import FrameSource


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--stride", type=int, default=5)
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


def convert_dataset(dataset_dir, output_dir, stride, split_of):
    """Convert the cameras of one dataset."""
    sources = [FrameSource(camera_dir) for camera_dir in sorted(dataset_dir.resolve().iterdir())]
    last_annotated = max(max(source.gt) for source in sources)
    for source in sources:
        convert_camera(source, output_dir, stride, last_annotated, split_of)


def convert_camera(source, output_dir, stride, last_annotated, split_of):
    """Convert one camera."""
    camera_dir = source.dir
    height, width = cv2.imread(str(camera_dir / "frames" / "000000.jpg")).shape[:2]
    for idx in range(0, min(last_annotated + 1, source.num_frames), stride):
        split = split_of(idx, source.num_frames)
        name = f"{camera_dir.name}_{idx:06d}"
        (output_dir / "images" / split / f"{name}.jpg").symlink_to(camera_dir / "frames" / f"{idx:06d}.jpg")
        write_label(output_dir / "labels" / split / f"{name}.txt", source.gt[idx], width, height)


if __name__ == "__main__":
    args = parse_args()
    output_dir = args.output_dir.resolve()

    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True)
        (output_dir / "labels" / split).mkdir(parents=True)

    for dataset_dir in args.train:
        convert_dataset(dataset_dir, output_dir, args.stride, lambda idx, n: "train" if idx < n - num_calib_frames(n) else "val")
    for dataset_dir in args.test:
        convert_dataset(dataset_dir, output_dir, args.stride, lambda idx, n: "test")

    (output_dir / "data.yaml").write_text(f"path: {output_dir}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n")
