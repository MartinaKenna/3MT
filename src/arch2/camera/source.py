"""Frame source for the perception pipeline."""

import json
import time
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

    # Frames dropped to keep up in real time: only if run as live source
    dropped = 0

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


class LiveSource(FrameSource):
    """Source that plays a camera directory like a live camera.

    Frames come at the camera frame rate. Frames that pass while the pipeline is busy are dropped.
    """

    def __init__(self, camera_dir):
        super().__init__(camera_dir)
        self.dropped = 0

    def __iter__(self):
        start = time.monotonic()
        idx = 0
        while idx < self.num_frames:
            # Jump to the latest frame if the pipeline fell behind, else wait for the next frame
            due = int((time.monotonic() - start) * self.fps)
            if due > idx:
                self.dropped += min(due, self.num_frames) - idx
                idx = due
                if idx >= self.num_frames:
                    return
            time.sleep(max(0.0, start + idx / self.fps - time.monotonic()))
            frame = cv2.imread(str(self.dir / "frames" / f"{idx:06d}.jpg"))
            yield idx, frame, None if self.gt is None else self.gt[idx]
            idx += 1


class SyncedSource(FrameSource):
    """Source that plays a camera directory in lockstep with the other cameras.

    Before each frame, waits at the barrier until every camera is ready for it.
    """

    def __init__(self, camera_dir, barrier):
        super().__init__(camera_dir)
        self.barrier = barrier

    def __iter__(self):
        start = None
        for idx, frame, gt in super().__iter__():
            self.barrier(idx)
            if start is None:
                start = time.monotonic()
            time.sleep(max(0.0, start + idx / self.fps - time.monotonic()))
            yield idx, frame, gt
