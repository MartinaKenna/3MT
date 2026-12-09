"""Person detection adapter. The rest of the project does not import ML libraries."""

from dataclasses import dataclass
import math
import os
from pathlib import Path


@dataclass(frozen=True)
class Detection:
    detection_id: int
    bbox: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class DetectorConfig:
    model: str = 'yolo26n.pt'
    confidence: float = 0.25
    image_size: int = 1280
    device: str = 'cpu'
    augment: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError('Confidence must be finite and between 0 and 1')
        if self.image_size <= 0 or self.image_size % 32:
            raise ValueError('Image size must be a positive multiple of 32')
        if type(self.augment) is not bool:
            raise ValueError('Augment must be boolean')


class PersonDetector:
    """Load a pretrained model once and detect people without reference labels."""

    def __init__(self, config: DetectorConfig, project: Path) -> None:
        self.config = config
        config_dir = project / '.yolo'
        config_dir.mkdir(exist_ok=True)
        os.environ.setdefault('YOLO_CONFIG_DIR', str(config_dir))
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError('YOLO dependencies are missing. Use .venv/Scripts/python.exe or follow README.md.') from exc
        weights = Path(config.model)
        if not weights.is_absolute():
            weights = project / 'weights' / weights
        weights.parent.mkdir(parents=True, exist_ok=True)
        self.weights = weights
        self.model = YOLO(str(weights))
        person_classes = [key for key, name in self.model.names.items() if name == 'person']
        if len(person_classes) != 1:
            raise ValueError('The selected model must have one class named person')
        self.person_class = person_classes[0]

    def detect(self, image: Path) -> tuple[list[Detection], dict[str, float]]:
        if not image.is_file():
            raise FileNotFoundError(image)
        result = self.model.predict(source=str(image), classes=[self.person_class],
                                    conf=self.config.confidence, imgsz=self.config.image_size,
                                    device=self.config.device, augment=self.config.augment,
                                    save=False, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        # Confidence ordering also defines deterministic evaluation order and display IDs.
        ordered = sorted(zip(boxes, scores), key=lambda item: (-item[1], tuple(item[0])))
        detections = [Detection(i, tuple(box), float(score))
                      for i, (box, score) in enumerate(ordered, start=1)]
        return detections, dict(result.speed)
