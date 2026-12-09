"""Real detection + real per-camera tracking + the collaborator's correlation-clustering
design ("Francesco's method"), evaluated with the actual IDF1/MOTA multi-camera tracking
metric (via py-motmetrics), on MTMMC.

This is the real-track counterpart to mtmmc_correlation_clustering_eval.py (which runs
correlation clustering on GT-oracle tracks only) and the correlation-clustering counterpart
to mtmmc_real_pipeline_eval.py (which runs this project's own clustering/clustering_veto
Matcher on real tracks). Reuses the real detection+tracking pipeline exactly as built there
(same detector, same BoT-SORT adapter, same appearance encoder, same frame-rate/stride
convention) and the correlation-clustering graph construction/solve exactly as built in the
GT-oracle script (same score_scale/score_bias defaults, same `correlation_clustering`
library call) -- only the identity-resolution algorithm differs from mtmmc_real_pipeline_eval.py,
and only the track source (real BoT-SORT output, not anonymized GT) differs from
mtmmc_correlation_clustering_eval.py, so results are directly comparable to both.

This project's own CameraAgent/MatcherAgent/Observer/TupleCentre architecture is intentionally
bypassed here, exactly as in mtmmc_correlation_clustering_eval.py: this script is a standalone
comparative test of an external clustering algorithm against this project's own Matcher, not a
replacement for the Matcher inside the agent architecture, which is unmodified and unaffected
by this script.

Development-set result, single run, no seed variation. GPU strongly recommended for the
detection+encoding pass.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import networkx as nx
import numpy as np

from agents.models import LocalTrack
from detection.detector import DetectorConfig, PersonDetector
from mtmmc_real_pipeline_eval import iou_matrix_xywh, parse_and_extract
from reid.appearance import AppearanceSubsequenceScorer, PersonAppearance
from tracking.local_tracking import BoTSortAdapter, TrackingConfig

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tar', type=Path, required=True)
    parser.add_argument('--scene', default='s01')
    parser.add_argument('--cameras', type=int, nargs='+', default=list(range(1, 17)))
    parser.add_argument('--frame-start', type=int, default=0)
    parser.add_argument('--frame-end', type=int, default=7362)
    parser.add_argument('--fps', type=float, default=23.0,
                        help='Confirmed from s01/seqinfo.ini (frameRate=23), not an assumption.')
    parser.add_argument('--eval-stride-seconds', type=float, default=1.0,
                        help='1.0 reproduces the MTMMC paper\'s own "1 FPS" multi-camera evaluation rate.')
    parser.add_argument('--detector-model', default='yolo26n.pt')
    parser.add_argument('--detector-confidence', type=float, default=.1)
    parser.add_argument('--detector-image-size', type=int, default=1280)
    parser.add_argument('--device', default='0')
    parser.add_argument('--tracker-high-threshold', type=float, default=.25)
    parser.add_argument('--tracker-low-threshold', type=float, default=.1)
    parser.add_argument('--tracker-new-track-threshold', type=float, default=.25)
    parser.add_argument('--tracker-lost-buffer-frames', type=int, default=4)
    parser.add_argument('--tracker-match-threshold', type=float, default=.8)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/osnet-mtmmc-finetuned.pt')
    parser.add_argument('--score-scale', type=float, default=1.0,
                        help="Collaborator's own default (matcher.py SCORE_SCALE).")
    parser.add_argument('--score-bias', type=float, default=-0.8,
                        help="Collaborator's own default (matcher.py SCORE_BIAS) -- decision "
                             "boundary at similarity 0.80.")
    parser.add_argument('--max-clusters', type=int, default=400,
                        help="correlation_clustering's 's' parameter -- NOT the library default "
                             "of 10. Real per-camera tracking produces far more local tracks "
                             "than the GT-oracle script's anonymized ones (fragmentation is not "
                             "filtered out here), so this default is higher than that script's.")
    parser.add_argument('--cc-max-iter', type=int, default=50, help="correlation_clustering's own default.")
    parser.add_argument('--max-iou-distance', type=float, default=.5, help='motmetrics matching gate.')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    stride = round(args.fps * args.eval_stride_seconds)
    if stride < 1:
        parser.error('eval_stride_seconds too small for the given fps (rounds to under 1 frame)')
    eval_frames = list(range(args.frame_start, args.frame_end, stride))
    print(f'{len(eval_frames)} evaluated frames per camera (stride {stride} frames, '
         f'~{stride / args.fps:.2f}s), {len(args.cameras)} cameras -> '
         f'{len(eval_frames) * len(args.cameras)} images', flush=True)

    needed_images = {(camera, frame) for camera in args.cameras for frame in eval_frames}
    gt_by_camera_frame, _ = parse_and_extract(args.tar, args.scene, args.cameras, eval_frames,
                                              needed_images, args.work_dir)

    detector_config = DetectorConfig(model=args.detector_model, confidence=args.detector_confidence,
                                     image_size=args.detector_image_size, device=args.device)
    detector = PersonDetector(detector_config, ROOT)
    appearance_encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
    tracker_config = TrackingConfig(high_threshold=args.tracker_high_threshold, low_threshold=args.tracker_low_threshold,
                                    new_track_threshold=args.tracker_new_track_threshold,
                                    lost_buffer_frames=args.tracker_lost_buffer_frames,
                                    match_threshold=args.tracker_match_threshold)
    trackers = {camera: BoTSortAdapter(camera, tracker_config, use_appearance=True) for camera in args.cameras}

    hypothesis_by_camera_frame: dict[tuple[int, int], list] = {}
    detection_seconds, tracking_seconds = 0., 0.
    for camera in args.cameras:
        for frame in eval_frames:
            image_path = args.work_dir / f'images/C{camera}/{frame:08d}.png'
            t0 = time.perf_counter()
            detections, _ = detector.detect(image_path)
            detection_seconds += time.perf_counter() - t0
            features = appearance_encoder.encode(image_path, detections) if detections else np.zeros((0, 512), np.float32)
            t0 = time.perf_counter()
            observed = trackers[camera].update(f'{frame:08d}', frame / args.fps, detections, features=features)
            tracking_seconds += time.perf_counter() - t0
            hypothesis_by_camera_frame[(camera, frame)] = [(box.local_track_id, box.bbox) for box in observed]
        print(f'Camera {camera}: tracked {len(eval_frames)} frames, '
             f'{len(trackers[camera].completed_tracks())} local tracks', flush=True)

    local_tracks: list[LocalTrack] = []
    for camera, tracker in trackers.items():
        local_tracks.extend(tracker.completed_tracks())
    print(f'{len(local_tracks)} total real per-camera tracks across {len(args.cameras)} cameras', flush=True)

    scorer = AppearanceSubsequenceScorer(appearance_encoder, args.work_dir)

    graph_started = time.perf_counter()
    graph = nx.Graph()
    for track in local_tracks:
        graph.add_node(track.key)
    edges_added, positive, negative = 0, 0, 0
    for i, first in enumerate(local_tracks):
        for second in local_tracks[i + 1:]:
            if first.camera_id == second.camera_id:
                continue
            score = scorer.score(first, second)
            if score is None:
                continue
            weight = args.score_scale * score + args.score_bias
            graph.add_edge(first.key, second.key, weight=weight, source='matcher')
            edges_added += 1
            positive += weight >= 0
            negative += weight < 0
        if (i + 1) % 200 == 0 or i + 1 == len(local_tracks):
            print(f'Signed graph progress: {i + 1}/{len(local_tracks)} tracks compared, '
                 f'{time.perf_counter()-graph_started:.1f}s elapsed, {scorer.calls} scorer calls', flush=True)
    print(f'Signed graph built in {time.perf_counter()-graph_started:.1f}s: {graph.number_of_nodes()} nodes, '
         f'{edges_added} edges ({positive} positive, {negative} negative)', flush=True)

    from correlation_clustering.correlation import cluster_correlation_search
    cc_started = time.perf_counter()
    clusters, stats = cluster_correlation_search(graph, s=args.max_clusters, max_iter=args.cc_max_iter)
    cc_seconds = time.perf_counter() - cc_started
    print(f'correlation_clustering done in {cc_seconds:.1f}s: {len(clusters)} clusters, stats={stats}', flush=True)

    global_id: dict[tuple[int, int], int] = {}
    next_id = 1
    for cluster in clusters:
        for key in cluster:
            global_id[key] = next_id
        next_id += 1
    all_keys = {track.key for track in local_tracks}
    unclustered = 0
    for key in all_keys - set(global_id):
        global_id[key] = next_id
        next_id += 1
        unclustered += 1
    if unclustered:
        print(f'{unclustered} local tracks were not placed in any correlation_clustering '
             f'cluster; each kept as its own singleton global ID', flush=True)

    import motmetrics as mm
    acc = mm.MOTAccumulator(auto_id=False)
    frame_counter = 0
    for camera in args.cameras:
        for frame in eval_frames:
            gt_rows = gt_by_camera_frame.get((camera, frame), [])
            gt_ids = [person for person, _ in gt_rows]
            gt_boxes = [box for _, box in gt_rows]
            hyp_rows = hypothesis_by_camera_frame.get((camera, frame), [])
            hyp_ids = [global_id[(camera, local_id)] for local_id, _ in hyp_rows]
            hyp_boxes_xyxy = [box for _, box in hyp_rows]
            hyp_boxes = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in hyp_boxes_xyxy]
            dist = iou_matrix_xywh(gt_boxes, hyp_boxes, max_iou=args.max_iou_distance)
            acc.update(gt_ids, hyp_ids, dist, frameid=frame_counter)
            frame_counter += 1

    metric_host = mm.metrics.create()
    summary = metric_host.compute(acc, metrics=['idf1', 'idp', 'idr', 'mota', 'motp', 'num_switches',
                                                'num_false_positives', 'num_misses', 'num_fragmentations',
                                                'num_objects', 'num_predictions', 'num_unique_objects'],
                                  name='mtmmc_real_correlation_clustering')
    metrics_dict = {k: (None if np.isnan(v) else float(v)) for k, v in summary.iloc[0].items()}
    print(json.dumps(metrics_dict, indent=2), flush=True)

    metadata = dict(
        schema_version=1, note=__doc__.strip(), scene=args.scene, cameras=args.cameras,
        frame_start=args.frame_start, frame_end=args.frame_end, fps=args.fps,
        eval_stride_seconds=args.eval_stride_seconds, eval_frames_per_camera=len(eval_frames),
        total_evaluated_images=len(eval_frames) * len(args.cameras),
        detector=asdict(detector_config), tracker=asdict(tracker_config), checkpoint=str(args.checkpoint),
        clustering_algorithm='correlation_clustering (collaborator design, PyPI correlation-clustering)',
        score_scale=args.score_scale, score_bias=args.score_bias, max_clusters_s=args.max_clusters,
        cc_max_iter=args.cc_max_iter, cc_stats=stats, max_iou_distance=args.max_iou_distance,
        local_tracks=len(local_tracks), identity_groups=len(clusters), unclustered_tracks=unclustered,
        graph_edges=edges_added, graph_positive_edges=positive, graph_negative_edges=negative,
        matcher_calls=scorer.calls, cc_seconds=cc_seconds,
        detection_seconds=detection_seconds, tracking_seconds=tracking_seconds,
        metrics=metrics_dict, elapsed_seconds=time.perf_counter() - started)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
