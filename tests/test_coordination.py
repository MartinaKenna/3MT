import unittest
from dataclasses import asdict
from pathlib import Path

from agents.camera_agent import CameraAgent
from demos.coordination_demo import run_demo
from agents.models import CameraInput
from agents.workspace import TupleCentre


class CoordinationTests(unittest.TestCase):
    def test_real_frame_publishes_60_observations_without_reference_ids(self):
        sample = Path(__file__).resolve().parents[1] / 'data/00000000.json'
        workspace, references = run_demo(sample)
        observations = workspace.inspect()
        self.assertEqual(len(observations), 60)
        self.assertEqual(len(workspace.inspect(1)), 33)
        self.assertEqual(len(workspace.inspect(2)), 27)
        self.assertEqual(len(references), 60)
        for observation in observations:
            self.assertEqual(set(asdict(observation)), {'frame_id', 'camera_id', 'local_observation_id', 'bbox', 'embedding'})
            self.assertIsNone(observation.embedding)
        shared_reference = [o for o in observations if references[o.key] == 122]
        self.assertEqual({o.camera_id for o in shared_reference}, {1, 2})
        self.assertEqual(len({o.key for o in shared_reference}), 2)

    def test_local_ids_are_scoped_to_camera_and_frame(self):
        workspace = TupleCentre()
        first, second = CameraAgent(1, workspace), CameraAgent(2, workspace)
        box = (1, 2, 30, 40)
        a = first.receive(CameraInput('frame0', 1, box))
        b = second.receive(CameraInput('frame0', 2, box))
        c = first.receive(CameraInput('frame0', 1, (10, 20, 40, 50)))
        d = first.receive(CameraInput('frame1', 1, box))
        self.assertEqual([o.local_observation_id for o in (a, b, c, d)], [1, 1, 2, 1])
        self.assertEqual(len({o.key for o in workspace.inspect()}), 4)

    def test_wrong_camera_and_duplicate_publish_do_not_change_workspace(self):
        workspace = TupleCentre()
        agent = CameraAgent(1, workspace)
        with self.assertRaises(ValueError):
            agent.receive(CameraInput('frame', 2, (1, 2, 3, 4)))
        self.assertEqual(workspace.inspect(), ())
        observation = agent.receive(CameraInput('frame', 1, (1, 2, 3, 4)))
        snapshot = workspace.inspect()
        with self.assertRaises(ValueError):
            workspace.publish(observation)
        agent.receive(CameraInput('frame', 1, (2, 3, 4, 5)))
        self.assertEqual(len(snapshot), 1)
        self.assertEqual(len(workspace.inspect()), 2)


if __name__ == '__main__':
    unittest.main()
