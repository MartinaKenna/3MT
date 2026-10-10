"""Contract tests for synchronized image evidence and a replaceable BEV matcher."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from agents.camera_agent import CameraAgent
from agents.matcher import MatcherAgent, MockPairScorer
from agents.observer import ObserverAgent
from agents.models import CameraFrame, GlobalTrackObservation
from agents.workspace import TupleCentre


class MockBEVBackend:
    name = 'deterministic_test_backend'
    camera_ids = (1, 2)

    def __init__(self) -> None:
        self.calls = 0

    def infer(self, frame_id: str, frames: tuple[CameraFrame, ...]) -> tuple[GlobalTrackObservation, ...]:
        self.calls += 1
        if tuple(frame.camera_id for frame in frames) != self.camera_ids:
            raise AssertionError('Frames should be camera-sorted')
        return (GlobalTrackObservation(frame_id, 7, 2.25, 4.0, .91),)


class MultiViewAgentContractTests(unittest.TestCase):
    def test_camera_bundle_is_fused_by_one_matcher_and_persisted_by_observer(self) -> None:
        workspace = TupleCentre()
        cameras = [CameraAgent(camera_id, workspace) for camera_id in (1, 2)]
        for camera in cameras:
            camera.receive_frame('00001800', f'data/C{camera.camera_id}/00001800.png')
        backend = MockBEVBackend()
        matcher = MatcherAgent(workspace, MockPairScorer())
        result = matcher.process_multiview_frame('00001800', backend)
        self.assertEqual(backend.calls, 1)
        self.assertEqual(result[0].global_track_id, 7)
        self.assertEqual(len(workspace.inspect_camera_frames('00001800')), 2)
        self.assertEqual(workspace.inspect_global_frames()[0][1], result)

        with tempfile.TemporaryDirectory() as directory:
            observer = ObserverAgent(workspace, Path(directory) / 'observer')
            snapshot_path = observer.poll('synchronized BEV inference')
            saved = json.loads(snapshot_path.read_text(encoding='utf-8'))
            self.assertEqual(len(saved['camera_frames']), 2)
            self.assertEqual(saved['global_frames'][0]['observations'][0]['global_track_id'], 7)
            self.assertIsNone(observer.poll('unchanged'))

    def test_matcher_rejects_incomplete_camera_bundle(self) -> None:
        workspace = TupleCentre()
        CameraAgent(1, workspace).receive_frame('f0', 'camera-1.png')
        backend = MockBEVBackend()
        with self.assertRaisesRegex(ValueError, 'Incomplete synchronized bundle'):
            MatcherAgent(workspace, MockPairScorer()).process_multiview_frame('f0', backend)
        self.assertEqual(backend.calls, 0)
        self.assertEqual(workspace.inspect_global_frames(), ())

    def test_frame_and_result_publication_are_immutable(self) -> None:
        workspace = TupleCentre()
        workspace.publish_camera_frame(CameraFrame(1, 'f0', 'c1.png'))
        with self.assertRaisesRegex(ValueError, 'different content'):
            workspace.publish_camera_frame(CameraFrame(1, 'f0', 'other.png'))
        item = GlobalTrackObservation('f0', 1, 1.0, 2.0, .8)
        workspace.publish_global_frame('f0', (item,))
        with self.assertRaisesRegex(ValueError, 'immutable'):
            workspace.publish_global_frame('f0', (GlobalTrackObservation('f0', 1, 2.0, 2.0, .8),))


if __name__ == '__main__':
    unittest.main()
