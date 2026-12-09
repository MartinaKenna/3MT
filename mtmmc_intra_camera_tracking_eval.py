"""Intra-camera tracking comparison on MTMMC: real detection + real per-camera tracking only,
scored per camera against MTMMC's own ground-truth identities -- no CameraAgent, Matcher or
cross-camera resolution at all.

This isolates exactly the stage the user's explicit pivot instruction (2026-11-28,
docs/research_log.md) asked to focus on: the per-camera tracker, decoupled from the
cross-camera Matcher that D49-D60 already measured separately. D54's real full-pipeline run
found two candidate bottlenecks entangled together (58.4% detection miss rate, and track
fragmentation plausibly from BoT-SORT's short lost-buffer) -- this script lets each be tested
on its own, at single-camera granularity, without the O(total_tracks^2) cross-camera
compare_tracks cost that dominated D54's runtime.

Metric: official per-camera IDF1/MOTA via py-motmetrics (Ristani et al. 2016 identity-aware
bipartite matching), one MOTAccumulator per camera, aggregated with motmetrics' own
`compute_many(..., generate_overall=True)` -- the standard multi-sequence MOTChallenge
convention (a single pooled accumulator over all per-camera accumulators), not an ad hoc
average. Reuses mtmmc_real_pipeline_eval.py's already-reviewed `parse_and_extract` (one
sequential tar pass for GT+images) and `iou_matrix_xywh` (the NumPy-2.0-safe IoU-distance
reimplementation), rather than duplicating either.

Tracker backend is selectable (`--tracker botsort|bytetrack`, tracking/local_tracking.py's
`build_adapter`) so the two can be compared under identical detections. Appearance-gated
BoT-SORT (`--use-appearance`) is optional and not available for ByteTrack (no ReID stage in
ultralytics' plain BYTETracker).

Development-set result, not a paper-ready claim. No ground truth is used by the tracker
itself -- only afterward, to score it.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from detection.detector import DetectorConfig, PersonDetector
from mtmmc_real_pipeline_eval import iou_matrix_xywh, parse_and_extract
from tracking.local_tracking import TrackingConfig, build_adapter

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tar', type=Path, required=True)
    parser.add_argument('--scene', default='s01')
    parser.add_argument('--cameras', type=int, nargs='+', default=list(range(1, 17)))
    parser.add_argument('--frame-start', type=int, default=0)
    parser.add_argument('--frame-end', type=int, default=7362)
    parser.add_argument('--fps', type=float, default=23.0)
    parser.add_argument('--eval-stride-seconds', type=float, default=1.0)
    parser.add_argument('--detector-model', default='yolo26n.pt')
    parser.add_argument('--detector-confidence', type=float, default=.1)
    parser.add_argument('--detector-image-size', type=int, default=1280)
    parser.add_argument('--detector-augment', action='store_true',
                        help='Test-time augmentation (multi-scale+flip, D68): a real single-image '
                             'recall gain, not yet confirmed at this tracking level.')
    parser.add_argument('--device', default='0')
    parser.add_argument('--tracker', choices=['botsort', 'bytetrack'], default='botsort')
    parser.add_argument('--use-appearance', action='store_true',
                        help='BoT-SORT only: gate association with the MTMMC-finetuned OSNet encoder.')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/osnet-mtmmc-finetuned.pt')
    parser.add_argument('--tracker-high-threshold', type=float, default=.25)
    parser.add_argument('--tracker-low-threshold', type=float, default=.1)
    parser.add_argument('--tracker-new-track-threshold', type=float, default=.25)
    parser.add_argument('--tracker-lost-buffer-frames', type=int, default=4)
    parser.add_argument('--tracker-match-threshold', type=float, default=.8)
    parser.add_argument('--tracker-appearance-threshold', type=float, default=.8,
                        help='BoT-SORT only: ultralytics appearance_thresh (higher = stricter embedding-distance gate).')
    parser.add_argument('--tracker-proximity-threshold', type=float, default=.5,
                        help='BoT-SORT only: ultralytics proximity_thresh (IoU gate on using appearance at all).')
    parser.add_argument('--max-iou-distance', type=float, default=.5)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--name', required=True, help='Run label, e.g. botsort_generic or bytetrack_finetuned.')
    args = parser.parse_args()
    if args.use_appearance and args.tracker != 'botsort':
        parser.error('--use-appearance requires --tracker botsort (ByteTrack has no ReID stage)')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    stride = round(args.fps * args.eval_stride_seconds)
    if stride < 1:
        parser.error('eval_stride_seconds too small for the given fps (rounds to under 1 frame)')
    eval_frames = list(range(args.frame_start, args.frame_end, stride))
    print(f'{len(eval_frames)} evaluated frames per camera (stride {stride} frames), '
         f'{len(args.cameras)} cameras -> {len(eval_frames) * len(args.cameras)} images', flush=True)

    needed_images = {(camera, frame) for camera in args.cameras for frame in eval_frames}
    gt_by_camera_frame, _ = parse_and_extract(args.tar, args.scene, args.cameras, eval_frames,
                                              needed_images, args.work_dir)

    detector_config = DetectorConfig(model=args.detector_model, confidence=args.detector_confidence,
                                     image_size=args.detector_image_size, device=args.device,
                                     augment=args.detector_augment)
    detector = PersonDetector(detector_config, ROOT)
    appearance_encoder = None
    if args.use_appearance:
        from reid.appearance import PersonAppearance
        appearance_encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
    tracker_config = TrackingConfig(high_threshold=args.tracker_high_threshold, low_threshold=args.tracker_low_threshold,
                                    new_track_threshold=args.tracker_new_track_threshold,
                                    lost_buffer_frames=args.tracker_lost_buffer_frames,
                                    match_threshold=args.tracker_match_threshold,
                                    appearance_threshold=args.tracker_appearance_threshold,
                                    proximity_threshold=args.tracker_proximity_threshold)
    trackers = {camera: build_adapter(args.tracker, camera, tracker_config, use_appearance=args.use_appearance)
               for camera in args.cameras}

    hypothesis_by_camera_frame: dict[tuple[int, int], list] = {}
    detection_seconds = tracking_seconds = appearance_seconds = 0.
    for camera in args.cameras:
        for frame in eval_frames:
            image_path = args.work_dir / f'images/C{camera}/{frame:08d}.png'
            t0 = time.perf_counter()
            detections, _ = detector.detect(image_path)
            detection_seconds += time.perf_counter() - t0
            features = None
            if appearance_encoder is not None:
                t0 = time.perf_counter()
                features = appearance_encoder.encode(image_path, detections) if detections else np.zeros((0, 512), np.float32)
                appearance_seconds += time.perf_counter() - t0
            t0 = time.perf_counter()
            observed = trackers[camera].update(f'{frame:08d}', frame / args.fps, detections, features=features)
            tracking_seconds += time.perf_counter() - t0
            hypothesis_by_camera_frame[(camera, frame)] = [(box.local_track_id, box.bbox) for box in observed]
        print(f'Camera {camera}: tracked {len(eval_frames)} frames, '
             f'{len(trackers[camera].completed_tracks())} local tracks', flush=True)

    local_track_counts = {camera: len(tracker.completed_tracks()) for camera, tracker in trackers.items()}
    print(f'{sum(local_track_counts.values())} total real per-camera tracks across {len(args.cameras)} cameras '
         f'({args.tracker}{" + appearance" if args.use_appearance else ""})', flush=True)

    import motmetrics as mm
    accumulators, names = [], []
    for camera in args.cameras:
        acc = mm.MOTAccumulator(auto_id=False)
        for frame_counter, frame in enumerate(eval_frames):
            gt_rows = gt_by_camera_frame.get((camera, frame), [])
            gt_ids = [person for person, _ in gt_rows]
            gt_boxes = [box for _, box in gt_rows]
            hyp_rows = hypothesis_by_camera_frame.get((camera, frame), [])
            hyp_ids = [local_id for local_id, _ in hyp_rows]
            hyp_boxes_xyxy = [box for _, box in hyp_rows]
            hyp_boxes = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in hyp_boxes_xyxy]
            dist = iou_matrix_xywh(gt_boxes, hyp_boxes, max_iou=args.max_iou_distance)
            acc.update(gt_ids, hyp_ids, dist, frameid=frame_counter)
        accumulators.append(acc)
        names.append(f'camera_{camera}')

    metric_host = mm.metrics.create()
    metric_names = ['idf1', 'idp', 'idr', 'mota', 'motp', 'num_switches', 'num_false_positives',
                    'num_misses', 'num_fragmentations', 'num_objects', 'num_predictions', 'num_unique_objects']
    summary = metric_host.compute_many(accumulators, metrics=metric_names, names=names, generate_overall=True)
    per_camera_metrics = {camera: {k: (None if np.isnan(v) else float(v)) for k, v in row.items()}
                         for camera, row in zip([f'camera_{c}' for c in args.cameras], summary.loc[names].to_dict('records'))}
    overall_metrics = {k: (None if np.isnan(v) else float(v)) for k, v in summary.loc['OVERALL'].to_dict().items()}
    print(json.dumps(dict(overall=overall_metrics, per_camera=per_camera_metrics), indent=2), flush=True)

    metadata = dict(
        schema_version=1, note=__doc__.strip(), name=args.name, scene=args.scene, cameras=args.cameras,
        frame_start=args.frame_start, frame_end=args.frame_end, fps=args.fps,
        eval_stride_seconds=args.eval_stride_seconds, eval_frames_per_camera=len(eval_frames),
        total_evaluated_images=len(eval_frames) * len(args.cameras),
        detector=asdict(detector_config), tracker_backend=args.tracker, use_appearance=args.use_appearance,
        checkpoint=str(args.checkpoint) if args.use_appearance else None, tracker=asdict(tracker_config),
        max_iou_distance=args.max_iou_distance, local_tracks_per_camera=local_track_counts,
        total_local_tracks=sum(local_track_counts.values()),
        detection_seconds=detection_seconds, tracking_seconds=tracking_seconds, appearance_seconds=appearance_seconds,
        overall_metrics=overall_metrics, per_camera_metrics=per_camera_metrics,
        elapsed_seconds=time.perf_counter() - started)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
