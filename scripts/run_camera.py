"""Run the perception pipeline using a video as the source."""

from threemt.perception.pipeline import PerceptionPipeline
from threemt.perception.data.source import VideoSource as Source
from threemt.perception.data.frames import ImageFrameStore
from threemt.perception.detection.detector import (
        YOLODetector as Detector,
        LatencyDetector as Latency
)
from threemt.perception.tracking.tracker import BotSortTracker as Tracker
from threemt.perception.reid.reid_model import OSNetReID
from threemt.perception.tracking.tracklet import TrackletBuilder
from threemt.perception.visualization.visualizer import Visualizer

import os

if __name__ == "__main__":
    src_path = 'data/cam1.mp4'
    output_path = 'output/visualization/cam1_annotated.mp4'
    model_path = 'models/yolo_ft_wildtrack_qat.engine'
    camera_id = os.environ.get('CAMERA_ID', 'cam1')
    frame_store_path = f'output/{camera_id}/frames'

    patience = 30 

    with Source(video_path=src_path, max_frames=1000) as source:
        with ImageFrameStore(path=frame_store_path) as frame_store:
            with Visualizer(output_path=output_path, fps=source.fps) as visualizer:
                detector = Latency(Detector(weights=model_path))
                reid_model = OSNetReID()
                tracker = Tracker(patience=patience)
                tracklet_builder = TrackletBuilder(camera_id, patience)

                print(f'Running pipeline from src at {src_path}, reading at {source.fps} fps')
                print(f'Writing output to {output_path}')

                pipeline = PerceptionPipeline(
                    source, 
                    detector, 
                    reid_model,
                    tracker, 
                    tracklet_builder,
                    frame_store=frame_store,
                    visualizer=visualizer
                )
                pipeline.run()
