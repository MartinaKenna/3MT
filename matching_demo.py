"""Three synthetic observations; embeddings are hand-written, not from WILDTRACK."""

import argparse
import logging

from agents.camera_agent import CameraAgent
from agents.models import MatchingConfig
from agents.models import CameraInput
from agents.workspace import TupleCentre


def run_demo(threshold: float = MatchingConfig().acceptance_threshold) -> TupleCentre:
    config = MatchingConfig(threshold)
    workspace = TupleCentre()
    camera1 = CameraAgent(1, workspace, config)
    camera2 = CameraAgent(2, workspace, config)
    camera1.receive(CameraInput('simulated_frame', 1, (10, 20, 50, 100), (1.0, 0.0, 0.0)))
    camera2.receive(CameraInput('simulated_frame', 2, (30, 20, 70, 100), (0.98, 0.2, 0.0)))
    camera2.receive(CameraInput('simulated_frame', 2, (90, 20, 130, 100), (0.0, 1.0, 0.0)))
    # Publish first, then let camera 1 inspect the other camera's observations.
    # Camera 2 has the same capability, but does not compare in this tiny scenario.
    camera1.compare_observations()
    return workspace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threshold', type=float, default=MatchingConfig().acceptance_threshold,
                        help='Propose a belief when cosine similarity is at least this value (default: 0.9)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        workspace = run_demo(args.threshold)
    except ValueError as exc:
        parser.error(str(exc))
    print('SIMULATED DATA: no images, dataset identities or real embeddings are used.')
    print(f'Acceptance threshold: {args.threshold:.4f}')
    print(f'Published observations: {len(workspace.inspect())}')
    print(f'Identity beliefs: {len(workspace.inspect_beliefs())}')
    for belief in workspace.inspect_beliefs():
        print(f'Camera {belief.author_camera_id} proposes {belief.own_observation} <-> '
              f'{belief.other_observation}, similarity={belief.similarity:.4f}')
    print('A belief is a proposed association, not a resolved global identity.')


if __name__ == '__main__':
    main()
