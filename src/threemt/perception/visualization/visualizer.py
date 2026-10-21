"""Visualization utilities."""

import cv2
import colorsys

def get_color(track_id):
    """Generate track color."""
    # Pick a hue via golden ratio stepping 
    h = (track_id * 0.618033988749895)% 1.0 
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.95)
    # Convert to BRG for openCV
    b, r, g = map(lambda c: int(c * 255), (b, r, g))
    return b, r, g


class Visualizer:
    """Visualizer object for the perception pipeline.

    Receives frames and detections in online fashion and creates video
    with bounding boxes colored by track.
    """

    def __init__(self, output_path, fps, codec="mp4v", box_alpha=0.3):
        """Constructor.

        Args:
            output_path: path of the video visualization
            fps: fps of the video visualization
        """
        self.output_path = output_path
        # The writer is initialized lazely because the height and width of the video need to be known
        self.writer = None
        self.codec = codec
        self.fps = fps
        self.box_alpha = box_alpha
    
    def create_writer(self, w, h):    
        """Initialize video writer."""
        size = (w, h)
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, size)

    def write(self, frame, tracks):
        """Add a single visualization frame."""
        if self.writer is None:
            h, w = frame.shape[:2]
            self.create_writer(w, h)

        viz = frame.copy()
        overlay = frame.copy()
        for x1, y1, x2, y2, track_id, conf, *_ in tracks:
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            color = get_color(track_id) 
            label = f"{conf:.2f}"
            cv2.rectangle(viz, (x1, y1), (x2, y2), color)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.putText(viz, label, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            cv2.putText(overlay, label, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        viz = cv2.addWeighted(viz, 1 - self.box_alpha, overlay, self.box_alpha, 0)

        self.writer.write(viz)
    
    def close(self):
        """Release writer."""
        if self.writer is not None:
            self.writer.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
