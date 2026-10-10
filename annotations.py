"""Read WILDTRACK annotations using only the Python standard library."""

import json
import logging
from pathlib import Path

from agents.models import Observation

LOGGER = logging.getLogger(__name__)


def integer(value: object, label: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{label}: expected an integer")
    return value


def load_annotations(path: Path) -> list[Observation]:
    """Read all views, including absent and off-image annotations."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("The JSON document must contain a list of people")
    observations = []
    seen_people: set[int] = set()
    try:
        for record in records:
            person = integer(record["personID"], "personID")
            if person in seen_people:
                raise ValueError(f"Duplicate personID: {person}")
            seen_people.add(person)
            views = record["views"]
            if not isinstance(views, list):
                raise ValueError("views must be a list")
            seen_views: set[int] = set()
            for view in views:
                number = integer(view["viewNum"], "viewNum")
                if number not in range(7) or number in seen_views:
                    raise ValueError(f"Invalid or duplicate viewNum: {number}")
                seen_views.add(number)
                bbox = tuple(integer(view[k], k) for k in ("xmin", "ymin", "xmax", "ymax"))
                observations.append(Observation(path.stem, person, number + 1, bbox))
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid annotation format: expected personID, views and coordinates") from exc
    LOGGER.info("Loaded %s: %d people, %d view annotations", path.name, len(records), len(observations))
    return observations


def visible_people(
    observations: list[Observation], camera_id: int, width: int = 1920, height: int = 1080
) -> set[int]:
    """Return people whose bounding boxes intersect the image with positive area."""
    if camera_id not in range(1, 8):
        raise ValueError("Camera ID must be between 1 and 7")
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    return {o.person_id for o in observations if o.camera_id == camera_id and o.intersects_image(width, height)}
