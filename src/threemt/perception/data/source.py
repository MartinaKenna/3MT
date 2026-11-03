"""Frame sources for the perception pipeline."""

import cv2


class Source:
    """Abstract class representing frame source for perception pipeline."""


    def __iter__(self):
        """Create iterator that yields the frames and their indices."""
        pass

    def close(self):
        """Release resources."""
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class VideoSource(Source):
    """Source initialized from video.

    Decode one frame at a time.
    """

    def __init__(self, video_path, max_frames=None):
        """Args:
            video_path: path to the video
            max_frames: maximum number of frames extracted
                
        """
        self.cap = cv2.VideoCapture(video_path)
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.max_frames = max_frames

    def __iter__(self):
        """Create iterator that yields the frames of the video together with their indices."""
        idx = 0
        while self.cap.grab() and idx < self.max_frames:
            _, frame = self.cap.retrieve()
            yield (idx, frame)
            idx += 1

    def close(self):
        """Release video decoder."""
        self.cap.release()

    def __len__(self):
        """Return minimum of frame_count and max_frames."""
        return self.frame_count if self.max_frames is None else min(self.frame_count, self.max_frames)
