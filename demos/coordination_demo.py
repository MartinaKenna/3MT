"""Replay one WILDTRACK frame into two camera agents; no identity matching."""

import argparse
import logging
from pathlib import Path

from agents.camera_agent import CameraAgent
from annotations import load_annotations
from agents.models import CameraInput
from agents.workspace import TupleCentre

LOGGER = logging.getLogger(__name__)


def run_demo(path: Path, cameras: tuple[int, int] = (1, 2)) -> tuple[TupleCentre, dict[tuple[int, str, int], int]]:
    """Keep reference IDs in the evaluation harness, never inside agents/workspace."""
    if len(cameras) != 2 or cameras[0] == cameras[1] or any(c not in range(1, 8) for c in cameras):
        raise ValueError("Choose two different WILDTRACK cameras, from 1 to 7")
    annotations = load_annotations(path)
    workspace = TupleCentre()
    reference_ids: dict[tuple[int, str, int], int] = {}
    for camera in cameras:
        agent = CameraAgent(camera, workspace)
        visible = [a for a in annotations if a.camera_id == camera and a.intersects_image(1920, 1080)]
        # Simulate each camera's own ordering, independent of global identity labels.
        for annotation in sorted(visible, key=lambda a: a.bbox):
            detection = CameraInput(annotation.frame_id, camera, annotation.bbox)
            published = agent.receive(detection)
            reference_ids[published.key] = annotation.person_id
        LOGGER.info("CameraAgent %s published %s observations", camera, len(visible))
    return workspace, reference_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path(__file__).parent.parent / "data/00000000.json")
    parser.add_argument("--cameras", type=int, nargs=2, choices=range(1, 8), default=[1, 2])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        workspace, reference_ids = run_demo(args.annotations, tuple(args.cameras))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"TupleCentre: {len(workspace.inspect())} observations")
    for camera in args.cameras:
        observations = workspace.inspect(camera)
        print(f"Camera {camera}: {len(observations)} published observations")
        if observations:
            first = observations[0]
            print(f"  Example: frame={first.frame_id}, local_id={first.local_observation_id}, bbox={first.bbox}")
    print("Local IDs are scoped to a camera and frame. No cross-camera matching is performed.")
    print(f"Evaluation only: {len(reference_ids)} reference labels kept outside the agents and workspace.")


if __name__ == "__main__":
    main()
