"""Single-image geometric evaluation, not identity recognition or a full benchmark."""

from dataclasses import dataclass
import math

from detection.detector import Detection
from agents.models import Observation

Box = tuple[float, float, float, float]


def clip_box(box: Box, width: int, height: int) -> Box:
    x1, y1, x2, y2 = box
    return max(0, min(width, x1)), max(0, min(height, y1)), max(0, min(width, x2)), max(0, min(height, y2))


def intersection_over_union(first: Box, second: Box) -> float:
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    overlap = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = max(0, x2-x1) * max(0, y2-y1) + max(0, a2-a1) * max(0, b2-b1) - overlap
    return overlap / union if union else 0.0


@dataclass(frozen=True)
class BoxMatch:
    detection_id: int
    reference_id: int
    iou: float


@dataclass(frozen=True)
class Evaluation:
    matches: tuple[BoxMatch, ...]
    missed_reference_ids: tuple[int, ...]
    unmatched_detection_ids: tuple[int, ...]

    @property
    def precision(self) -> float | None:
        count = len(self.matches) + len(self.unmatched_detection_ids)
        return len(self.matches) / count if count else None

    @property
    def recall(self) -> float | None:
        count = len(self.matches) + len(self.missed_reference_ids)
        return len(self.matches) / count if count else None


def evaluate(detections: list[Detection], references: list[Observation], threshold: float = 0.5,
             width: int = 1920, height: int = 1080) -> Evaluation:
    """Confidence-ordered greedy one-to-one matching using image-clipped boxes."""
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('Evaluation IoU threshold must be finite and in (0, 1]')
    if width <= 0 or height <= 0:
        raise ValueError('Image dimensions must be positive')
    if len({d.detection_id for d in detections}) != len(detections):
        raise ValueError('Detection IDs must be unique within a camera')
    if len({r.person_id for r in references}) != len(references):
        raise ValueError('Reference IDs must be unique within a camera')
    remaining = {r.person_id: clip_box(r.bbox, width, height) for r in references
                 if r.intersects_image(width, height)}
    matches, unmatched = [], []
    for detection in sorted(detections, key=lambda d: (-d.confidence, d.detection_id)):
        box = clip_box(detection.bbox, width, height)
        candidates = [(intersection_over_union(box, reference), key) for key, reference in remaining.items()]
        score, reference_id = max(candidates, default=(0, -1), key=lambda pair: (pair[0], -pair[1]))
        if score >= threshold:
            matches.append(BoxMatch(detection.detection_id, reference_id, score))
            del remaining[reference_id]
        else:
            unmatched.append(detection.detection_id)
    return Evaluation(tuple(matches), tuple(sorted(remaining)), tuple(unmatched))
