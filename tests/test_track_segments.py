"""Appearance guard tests use image fixtures, never dataset identity labels."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

from agents.models import LocalTrack, TrackSample

@unittest.skipUnless(importlib.util.find_spec('numpy') and importlib.util.find_spec('cv2'), 'Optional image dependencies')
class SegmentTests(unittest.TestCase):
    def test_abrupt_change_splits_but_stable_and_missing_features_do_not(self):
        import numpy as np
        from tracking.track_segments import SegmentConfig, segment_boundaries
        samples=[TrackSample(str(i),i*.5,(0,0,10,20)) for i in range(4)]
        a=np.array([1.,0.]); b=np.array([0.,1.])
        events=segment_boundaries(samples,[a,a,b,b],SegmentConfig())
        self.assertEqual([e['index'] for e in events],[2])
        self.assertEqual(segment_boundaries(samples,[a,None,a,a],SegmentConfig()),[])

    def test_gap_splits_even_with_same_appearance(self):
        import numpy as np
        from tracking.track_segments import SegmentConfig, segment_boundaries
        samples=[TrackSample('0',0,(0,0,10,20)),TrackSample('1',2,(0,0,10,20))]
        events=segment_boundaries(samples,[np.ones(1),np.ones(1)],SegmentConfig())
        self.assertEqual(events[0]['reason'],'time_gap')

    def test_split_preserves_samples_boxes_and_parent_lineage(self):
        import cv2
        import numpy as np
        from tracking.track_segments import SegmentConfig, split_tracks
        with tempfile.TemporaryDirectory() as tmp:
            rows=[];samples=[]
            for i,color in enumerate(((0,0,255),(0,0,255),(255,0,0))):
                path=Path(tmp)/f'{i}.png';image=np.full((40,20,3),color,np.uint8);cv2.imwrite(str(path),image)
                samples.append(TrackSample(str(i),i*.5,(0,0,20,40)))
                rows.append(dict(camera=1,frame=str(i),image=str(path),image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    tracks=[dict(local_track_id=1,bbox=(0,0,20,40),confidence=.9,detection_id=7)]))
            tracks=[LocalTrack(1,1,0,1,None,tuple(samples))]
            result,updated,report=split_tracks(tracks,rows,SegmentConfig())
            self.assertEqual(len(result),2)
            self.assertEqual(tuple(s for t in result for s in t.samples),tuple(samples))
            self.assertEqual([r['tracks'][0]['local_track_id'] for r in updated],[1,1,2])
            self.assertEqual([r['tracks'][0]['local_track_id'] for r in rows],[1,1,1])
            self.assertEqual({r['parent_track_id'] for r in report['lineage']},{1})
            self.assertTrue(all(t.embedding is None for t in result))

    def test_invalid_config_and_small_crop_abstain(self):
        import numpy as np
        from tracking.track_segments import SegmentConfig, appearance
        with self.assertRaises(ValueError):SegmentConfig(minimum_similarity=float('nan'))
        self.assertIsNone(appearance(np.zeros((10,10,3),np.uint8),(1,1,2,2)))
