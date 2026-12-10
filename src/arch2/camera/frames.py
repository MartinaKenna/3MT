"""Local frame storage and retrieval."""

import cv2
from pathlib import Path


class FrameStore:
    """Save frames read from source.

    Abstract class: subclass to implement a concrete store.
    We define FrameStore as abstract to implement the context manager protocol.
    """

    def write(self, frame_idx, frame):
        """Write frame to store."""
        pass

    def read(self, frame_idx):
        """Read frame. Return None if the frame is not in the store."""
        pass

    def read_crop(self, frame_idx, box):
        """Read the part of a frame inside box."""
        frame = self.read(frame_idx)
        if frame is None:
            return None

        height, width = frame.shape[:2]
        x1, y1, x2, y2 = box
        x1, x2 = max(0, int(x1)), min(width, int(x2))
        y1, y2 = max(0, int(y1)), min(height, int(y2))

        return frame[y1:y2, x1:x2]

    def close(self):
        """Relase resources."""
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class ImageFrameStore(FrameStore):
    """Save incoming frames as single JPEG images."""

    def __init__(self, path, quality=95):
        """Constructor.

        Args:
            path: root folder for the frames
            quality: JPEG quality
        """
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.params = [cv2.IMWRITE_JPEG_QUALITY, quality]

    def path(self, frame_idx):
        """Return path of frame with given index."""
        return self.dir / f"{frame_idx:06d}.jpg"

    def write(self, frame_idx, frame):
        """Write frame."""
        cv2.imwrite(str(self.path(frame_idx)), frame)

    def read(self, frame_idx):
        """Read frame. Return None if the frame is not in the store."""
        return cv2.imread(str(self.path(frame_idx)))



class VideoFrameStore(FrameStore):
    """Save incoming frames as video stream."""

    def __init__(self, path, fps, size):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(path), fourcc, fps, size)

    def write(self, frame_idx, frame):
        self.writer.write(frame)

    def close(self):
        """Release writer."""
        if self.writer is not None:
            self.writer.release()
