import unittest

from agents.camera_agent import CameraAgent
from agents.models import MatchingConfig
from demos.matching_demo import run_demo
from agents.models import CameraInput
from agents.models import cosine_similarity
from agents.workspace import TupleCentre


class MatchingTests(unittest.TestCase):
    def test_similarity_known_vectors_and_invalid_embeddings(self):
        self.assertAlmostEqual(cosine_similarity((2, 0), (5, 0)), 1)
        self.assertAlmostEqual(cosine_similarity((1, 0), (0, 1)), 0)
        self.assertAlmostEqual(cosine_similarity((1, 0), (-1, 0)), -1)
        self.assertAlmostEqual(cosine_similarity((1e308, 1e308), (1, 1)), 1)
        for a, b in [((), ()), ((0, 0), (1, 0)), ((float('nan'),), (1,)),
                     ((float('inf'),), (1,)), ((1,), (1, 2))]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                cosine_similarity(a, b)

    def test_demo_proposes_only_similar_pair_and_threshold_changes_result(self):
        workspace = run_demo()
        self.assertEqual(len(workspace.inspect()), 3)
        beliefs = workspace.inspect_beliefs()
        self.assertEqual(len(beliefs), 1)
        self.assertEqual(beliefs[0].own_observation, (1, 'simulated_frame', 1))
        self.assertEqual(beliefs[0].other_observation, (2, 'simulated_frame', 1))
        self.assertAlmostEqual(beliefs[0].similarity, 0.9798040588)
        self.assertEqual(run_demo(0.99).inspect_beliefs(), ())
        self.assertEqual(len(run_demo(0.0).inspect_beliefs()), 2)

    def test_local_authorship_compatibility_and_repeated_comparisons(self):
        workspace = TupleCentre()
        a, b = CameraAgent(1, workspace), CameraAgent(2, workspace)
        box = (1, 2, 10, 20)
        a.receive(CameraInput('f', 1, box, (1, 0)))
        a.receive(CameraInput('f', 1, box))  # Real dataset input has no embedding.
        b.receive(CameraInput('different_frame', 2, box, (1, 0)))
        self.assertEqual(a.compare_observations(), ())
        b.receive(CameraInput('f', 2, box, (1, 0)))
        self.assertEqual(len(a.compare_observations()), 1)
        self.assertEqual(a.beliefs, workspace.inspect_beliefs())
        self.assertEqual(b.beliefs, ())
        self.assertEqual(a.compare_observations(), ())
        self.assertEqual(len(workspace.inspect_beliefs()), 1)
        # The other camera can independently form its own belief.
        self.assertEqual(len(b.compare_observations()), 1)
        self.assertEqual({x.author_camera_id for x in workspace.inspect_beliefs()}, {1, 2})

    def test_invalid_input_does_not_publish_or_consume_local_id(self):
        workspace = TupleCentre()
        camera = CameraAgent(1, workspace)
        with self.assertRaises(ValueError):
            camera.receive(CameraInput('f', 1, (1, 2, 3, 4), (0, 0)))
        self.assertEqual(workspace.inspect(), ())
        item = camera.receive(CameraInput('f', 1, (1, 2, 3, 4), (1, 0)))
        self.assertEqual(item.local_observation_id, 1)
        for value in (-2, 2, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                MatchingConfig(value)


if __name__ == '__main__':
    unittest.main()
