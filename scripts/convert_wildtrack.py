"""Convert the Wildtrack videos to the threemt.camera.source camera format.

We ignore the Wildtrack gt because it is only available on a subset of the frames.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import cv2


def parse_args():
    """Parse command line arguments."""
    parser = ArgumentParser()
    parser.add_argument("video_dir", type=Path, help="folder with the WILDTRACK videos")
    parser.add_argument("output_dir", type=Path, help="where to write one directory per camera")
    parser.add_argument("--max-seconds", type=float, default=320, help="length of video to convert")
    return parser.parse_args()


def convert_video(video_path, video_dir, max_seconds):
    """Convert one video to a camera directory."""
    (video_dir / "frames").mkdir(parents=True)
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    max_frames = int(max_seconds * fps)
    num_frames = 0
    while num_frames < max_frames and capture.grab():
        _, frame = capture.retrieve()
        cv2.imwrite(str(video_dir / "frames" / f"{num_frames:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        num_frames += 1
    info = {"fps": fps, "num_frames": num_frames}
    (video_dir / "camera.json").write_text(json.dumps(info, indent=2))
    capture.release()


if __name__ == "__main__":
    args = parse_args()

    for video_path in sorted(args.video_dir.glob("*.mp4")):
        convert_video(video_path, args.output_dir / video_path.stem, args.max_seconds)
