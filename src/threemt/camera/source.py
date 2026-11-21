"""Frame source for the perception pipeline."""

import json
from collections import defaultdict
from pathlib import Path

import cv2


class FrameSource:
    """Source reading a camera directory.

    Camera directory format:
        camera.json: {"fps", "num_frames"}
        frames/000000.jpg, 000001.jpg, ...: 0-indexed, contiguous
        gt.txt (optional): one box per line, "frame,id,top_x,top_y,w,h" in pixels
    """

    def __init__(self, camera_dir):
        self.dir = Path(camera_dir)

        info = json.loads((self.dir / "camera.json").read_text())
        self.fps = info["fps"]
        self.num_frames = info["num_frames"]

        gt_path = self.dir / "gt.txt"
        self.gt = None

        # Load gt if it exists
        if gt_path.exists():
            self.gt = defaultdict(list)
            for line in gt_path.read_text().splitlines():
                frame, person_id, x, y, w, h = line.split(",")
                x, y = float(x), float(y)
                self.gt[int(frame)].append((int(person_id), (x, y, x + float(w), y + float(h))))

    def __iter__(self):
        """Create iterator that yields the frame index, the frame and its ground truth."""
        for idx in range(self.num_frames):
            frame = cv2.imread(str(self.dir / "frames" / f"{idx:06d}.jpg"))
            yield idx, frame, None if self.gt is None else self.gt[idx]

    def __len__(self):
        return self.num_frames


