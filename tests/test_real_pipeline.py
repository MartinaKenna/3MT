"""Contracts for real adapters; no downloads, GPU or dataset required."""

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'.yolo'))
from agents.camera_agent import CameraAgent
from detection.detector import Detection
from agents.matcher import MatcherAgent
from tracking.sequence_matching import TrajectoryGate
from agents.models import LocalTrack, TrackSample
from agents.workspace import TupleCentre


def track(camera=1, points=((0., 0.),)*4, embedding=(1., 0.), kind='test'):
    samples = tuple(TrackSample(str(i), i*.5, (0, 0, 20, 50), p) for i,p in enumerate(points))
    return LocalTrack(camera, 1, 0, samples[-1].timestamp, embedding, samples, embedding_kind=kind)


class EvidenceContractTests(unittest.TestCase):
    def test_missing_or_incompatible_embedding_never_fabricates_a_match(self):
        for other in (track(2, embedding=None), track(2, kind='another_encoder')):
            ws = TupleCentre()
            camera = CameraAgent(1, ws)
            camera.receive_track(track())
            ws.publish_track(other)
            self.assertEqual(camera.compare_tracks(), ())
            self.assertEqual(ws.inspect_requests(), ())

    def test_camera_honors_pair_gate(self):
        ws = TupleCentre()
        camera = CameraAgent(1, ws, pair_gate=lambda a,b: False)
        camera.receive_track(track())
        ws.publish_track(track(2))
        self.assertEqual(camera.compare_tracks(), ())

    def test_matcher_abstention_is_unresolved_and_not_retried(self):
        class AbstainingScorer:
            name = 'test_missing_evidence'
            calls = 0
            def score(self, a, b):
                self.calls += 1
                return None
        ws = TupleCentre()
        cameras = [CameraAgent(c, ws) for c in (1, 2)]
        cameras[0].receive_track(track())
        cameras[1].receive_track(track(2, embedding=(.8, .6)))
        for camera in cameras:
            camera.compare_tracks()
        scorer = AbstainingScorer()
        matcher = MatcherAgent(ws, scorer)
        matcher.poll()
        for camera in cameras:
            camera.consume_matcher_results()
        for camera in cameras:
            camera.refresh_identity_view()
        self.assertEqual({b.state for b in ws.inspect_track_beliefs()}, {'unresolved'})
        self.assertTrue(ws.inspect_results()[0].reason)
        self.assertEqual(len(ws.inspect_identity_views()[0].groups), 2)
        revision = ws.revision
        matcher.poll()
        for camera in cameras:
            camera.compare_tracks(); camera.consume_matcher_results(); camera.refresh_identity_view()
        self.assertEqual((ws.revision, scorer.calls), (revision, 1))

    def test_geometry_needs_shared_reliable_times(self):
        gate = TrajectoryGate()
        self.assertTrue(gate(track(), track(2, points=((.3, .4),)*4)))
        self.assertFalse(gate(track(), track(2, points=((3., 0.),)*4)))
        self.assertFalse(gate(track(), track(2, points=(None,)*4)))
        self.assertFalse(gate(track(), track(2, points=((0., 0.),)*3+((5., 0.),))))
        shifted = replace(track(2), start_time=10, end_time=11.5,
                          samples=tuple(replace(s, timestamp=s.timestamp+10) for s in track(2).samples))
        self.assertFalse(gate(track(), shifted))

    def test_tracking_diagnostic_separates_switches_and_reacquisition(self):
        from tracking.tracking_evaluation import evaluate_tracking
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'annotations').mkdir()
            rows = []
            for i, local_id in enumerate((1, None, 2)):
                frame = f'{i:08d}'
                annotation = [dict(personID=900, views=[dict(viewNum=0, xmin=10, ymin=10, xmax=30, ymax=60)])]
                (root/'annotations'/f'{frame}.json').write_text(json.dumps(annotation))
                rows.append(dict(camera=1, frame=frame, tracks=[] if local_id is None else
                    [dict(local_track_id=local_id, bbox=(10,10,30,60), confidence=.9)]))
            result = evaluate_tracking(rows, root)
            self.assertEqual(result['per_camera']['1'], dict(gt=3, predicted=2, matched=2,
                missed=1, unmatched=0, id_changes=1, reacquisitions_after_miss=1))
            self.assertEqual(result['per_frame'][0]['references'][0]['reference_id'], 900)
            self.assertNotIn('reference_id', rows[0]['tracks'][0])


OPTIONAL = all(importlib.util.find_spec(m) for m in ('numpy', 'cv2', 'torch', 'ultralytics', 'lap'))


@unittest.skipUnless(OPTIONAL, 'Optional real pipeline dependencies are not installed')
class RealAdapterTests(unittest.TestCase):
    def test_recent_appearance_guard_detects_swap_hidden_by_smoothed_history(self):
        import numpy as np
        from types import SimpleNamespace
        from reid.appearance_tracking import appearance_veto
        track=SimpleNamespace(smooth_feat=np.array([1.,0.]),curr_feat=np.array([0.,1.]))
        detection=SimpleNamespace(curr_feat=np.array([1.,0.]))
        costs=np.zeros((1,1))
        self.assertEqual(appearance_veto(costs,[track],[detection],.6)[0,0],0.)
        self.assertEqual(appearance_veto(costs,[track],[detection],.6,True)[0,0],1.)
        track.appearance_gallery=[np.array([0.,1.]) for _ in range(6)]+[np.array([1.,0.])]
        self.assertEqual(appearance_veto(costs,[track],[detection],.6,gallery_quantile=25.)[0,0],1.)

    def test_weighted_appearance_cost_changes_assignment_without_hard_veto(self):
        import numpy as np
        from types import SimpleNamespace
        from reid.appearance_tracking import appearance_veto
        track=SimpleNamespace(smooth_feat=np.array([1.,0.]),curr_feat=np.array([1.,0.]))
        detections=[SimpleNamespace(curr_feat=np.array([1.,0.])),
                    SimpleNamespace(curr_feat=np.array([0.,1.]))]
        costs=np.array([[.2,.8]],dtype=float)
        result=appearance_veto(costs,[track],detections,.1,appearance_weight=.5)
        self.assertAlmostEqual(result[0,0],.1)
        self.assertAlmostEqual(result[0,1],.9)

    def test_appearance_veto_rejects_identity_change_even_in_low_confidence_stage(self):
        import numpy as np
        from tracking.local_tracking import BoTSortAdapter,TrackingConfig
        for confidence in (.95,.2):
            adapter=BoTSortAdapter(1,TrackingConfig(minimum_appearance_similarity=.6),use_appearance=True)
            adapter.update('0',0,[Detection(1,(100,100,150,250),.95)],features=np.array([[1.,0.]]))
            result=adapter.update('1',.5,[Detection(1,(100,100,150,250),confidence)],features=np.array([[0.,1.]]))
            self.assertEqual(result,())
            self.assertEqual(len(adapter.completed_tracks()[0].samples),1)

    def test_precomputed_appearance_keeps_identity_when_detection_order_reverses(self):
        import numpy as np
        from tracking.local_tracking import BoTSortAdapter
        adapter=BoTSortAdapter(1,use_appearance=True)
        boxes=[Detection(i,(100,100,150,250),.95) for i in (1,2)]
        first=adapter.update('0',0,boxes,features=np.eye(2,dtype=np.float32))
        second=adapter.update('1',.5,boxes,features=np.eye(2,dtype=np.float32)[::-1])
        self.assertEqual({b.local_track_id:b.detection_id for b in first},{1:1,2:2})
        self.assertEqual({b.local_track_id:b.detection_id for b in second},{1:2,2:1})
        with self.assertRaises(ValueError):adapter.update('2',1,boxes,features=np.ones((1,2)))
        self.assertEqual(adapter.backend.frame_id,2)

    @unittest.skipUnless((ROOT/'weights/osnet-msmt17.pt').is_file(), 'OSNet checkpoint not downloaded')
    def test_person_encoder_returns_aligned_unit_vectors(self):
        import numpy as np
        import cv2
        import torch
        from reid.appearance import PersonAppearance
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'person.png'
            pixels=np.zeros((100,80,3),np.uint8);pixels[:,:,1]=120
            cv2.imwrite(str(path),pixels)
            encoder=PersonAppearance(ROOT/'weights/osnet-msmt17.pt','cpu')
            features=encoder.encode(path,[Detection(i,(0,0,80,100),.9) for i in (1,2)])
            self.assertEqual(features.shape,(2,512))
            np.testing.assert_allclose(features[0],features[1],atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(features,axis=1),1,atol=1e-5)
            self.assertEqual(encoder.encode(path,[]).shape,(0,512))

    def test_botsort_keeps_id_through_movement_and_one_missing_frame(self):
        from tracking.local_tracking import BoTSortAdapter
        adapter = BoTSortAdapter(1)
        first = adapter.update('0', 0, [Detection(10, (100,100,150,250), .95)])[0]
        # Constructing another camera must not reset IDs of a live backend.
        other = BoTSortAdapter(2)
        other.update('0', 0, [Detection(99, (300,100,350,250), .95)])
        second = adapter.update('1', .5, [Detection(20, (102,100,152,250), .95)])[0]
        self.assertEqual(first.local_track_id, second.local_track_id)
        self.assertEqual(second.detection_id, 20)
        self.assertEqual(adapter.update('2', 1, []), ())
        third = adapter.update('3', 1.5, [Detection(30, (104,100,154,250), .95)])[0]
        self.assertEqual(third.local_track_id, first.local_track_id)
        completed = adapter.completed_tracks()
        self.assertEqual(len(completed), 1)
        self.assertEqual([s.timestamp for s in completed[0].samples], [0, .5, 1.5])
        self.assertIsNone(completed[0].embedding)
        self.assertEqual(completed[0].samples[-1].bbox, (104,100,154,250))

    def test_bytetrack_keeps_id_through_movement_and_one_missing_frame(self):
        from tracking.local_tracking import ByteTrackAdapter
        adapter = ByteTrackAdapter(1)
        first = adapter.update('0', 0, [Detection(10, (100,100,150,250), .95)])[0]
        second = adapter.update('1', .5, [Detection(20, (102,100,152,250), .95)])[0]
        self.assertEqual(first.local_track_id, second.local_track_id)
        self.assertEqual(adapter.update('2', 1, []), ())
        third = adapter.update('3', 1.5, [Detection(30, (104,100,154,250), .95)])[0]
        self.assertEqual(third.local_track_id, first.local_track_id)
        self.assertEqual(len(adapter.completed_tracks()[0].samples), 3)

    def test_bytetrack_rejects_appearance_configuration(self):
        from tracking.local_tracking import ByteTrackAdapter, TrackingConfig
        with self.assertRaises(ValueError):
            ByteTrackAdapter(1, use_appearance=True)
        with self.assertRaises(ValueError):
            ByteTrackAdapter(1, TrackingConfig(minimum_appearance_similarity=.6))
        with self.assertRaises(ValueError):
            ByteTrackAdapter(1).update('0', 0, [Detection(1, (0,0,20,50), .95)],
                                       features=__import__('numpy').zeros((1, 2)))

    def test_build_adapter_dispatches_by_backend_name(self):
        from tracking.local_tracking import build_adapter, BoTSortAdapter, ByteTrackAdapter
        self.assertIsInstance(build_adapter('botsort', 1), BoTSortAdapter)
        self.assertIsInstance(build_adapter('bytetrack', 1), ByteTrackAdapter)
        with self.assertRaises(ValueError):
            build_adapter('nonsense', 1)

    def test_botsort_threads_appearance_and_proximity_thresholds_to_backend(self):
        from tracking.local_tracking import BoTSortAdapter, TrackingConfig
        adapter = BoTSortAdapter(1, TrackingConfig(appearance_threshold=.6, proximity_threshold=.3))
        self.assertEqual(adapter.backend.appearance_thresh, .6)
        self.assertEqual(adapter.backend.proximity_thresh, .3)
        default = BoTSortAdapter(2)
        self.assertEqual(default.backend.appearance_thresh, .8)
        self.assertEqual(default.backend.proximity_thresh, .5)
        with self.assertRaises(ValueError):
            TrackingConfig(appearance_threshold=1.5)
        with self.assertRaises(ValueError):
            TrackingConfig(proximity_threshold=-.1)

    def test_invalid_tracker_input_does_not_advance_backend(self):
        from tracking.local_tracking import BoTSortAdapter, TrackingConfig
        adapter = BoTSortAdapter(1)
        box = Detection(1, (0,0,20,50), .95)
        adapter.update('0', 0, [box])
        for frame, time, detections in [('0', .5, [box]), ('1', 0, [box]), ('1', .5, [box,box])]:
            with self.assertRaises(ValueError):
                adapter.update(frame, time, detections)
        self.assertEqual(adapter.backend.frame_id, 1)
        self.assertEqual(len(adapter.update('1', .5, [box])), 1)
        with self.assertRaises(ValueError):
            TrackingConfig(lost_buffer_frames=1.5)

    def test_mask_alignment_and_unique_assignment(self):
        import numpy as np
        from reid.gait import normalize_gait_mask, normalize_mask, assign_masks
        mask = np.zeros((120,80), np.uint8)
        mask[10:110,20:50] = 1
        for normalize in (normalize_gait_mask, normalize_mask):
            result = normalize(mask)
            self.assertEqual(result.shape, (64,64))
            self.assertGreater(result.sum(), 0)
            self.assertLess(abs(float(np.nonzero(result)[1].mean())-32), 2)
            with self.assertRaises(ValueError):
                normalize(np.zeros((10,10), np.uint8))
        assigned = assign_masks([dict(local_track_id=i,bbox=(0,0,10,20)) for i in (1,2)], [(0,0,10,20)], .5)
        self.assertEqual(len(assigned), 1)

    @unittest.skipUnless((ROOT/'weights/gaitset-casia-e-60000.pt').is_file(), 'Verified GaitSet checkpoint not downloaded')
    def test_real_gait_embedding_is_order_invariant_normalized_and_rejects_empty_crop(self):
        import numpy as np
        import torch
        from reid.gait import GaitSetEncoder
        torch.set_num_threads(2)
        encoder = GaitSetEncoder(ROOT/'weights/gaitset-casia-e-60000.pt', 'cpu')
        masks = np.zeros((3,64,64), np.uint8)
        for i in range(3):
            masks[i,5:60,20+i:42+i] = 255
        a, b = np.array(encoder.encode(masks)), np.array(encoder.encode(masks[::-1]))
        self.assertEqual(a.shape, (15872,))
        np.testing.assert_allclose(a, b, atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(a)), 1., places=5)
        with self.assertRaises(ValueError):
            encoder.network.load_opengait({})
        masks[:] = 0
        masks[:,:,:5] = 255
        with self.assertRaises(ValueError):
            encoder.encode(masks)


if __name__ == '__main__':
    unittest.main()
