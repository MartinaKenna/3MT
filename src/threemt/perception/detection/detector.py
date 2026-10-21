"""Detection code."""

from ultralytics import YOLO

class Detector:
    """Base class for pedestrian detectors for the perception pipeline."""

    def detect(self, frame):
        """Run inference on a frame.
        
        Return detections as a list of box coordinates and confidences
        [(xyxy, conf)...].
        """
        pass

class YOLODetector(Detector):
    """COCO-trained YOLO26-Small implementation of Detector."""

    def __init__(self):
        self.model = YOLO("models/yolo26s.pt")

    def detect(self, frame):
        results = self.model(frame, classes = [0], verbose=False)
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        return [(coords, conf) for coords, conf in zip(xyxy, confs)]
