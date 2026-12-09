"""Smoke-test sweep of the Matcher's own tunables (assignment mode, cluster threshold,
matcher-acceptance threshold) on the real pipeline's cross-camera stage, to check whether
re-tuning the Matcher -- not the detector -- can move the full-pipeline IDF1 gap flagged in
D88 (32.27% vs. the paper's ~41.6%, at this project's own best-known ~4.6 FPS operating point).

Detection and tracking (and the OSNet appearance embedding cache, keyed by track identity, not
by any swept threshold) run ONCE; only the cheap cross-camera coordination stage (compare_tracks
re-published on a fresh TupleCentre per trial, MatcherAgent.poll(), consume_matcher_results(),
resolve_view(), motmetrics scoring) is re-run per sweep point, reusing the already-computed
embeddings. This follows the real CameraAgent/MatcherAgent/Observer/TupleCentre code paths
exactly (no separate re-implementation of clustering/acceptance logic), so every reported
number is a genuine run of this project's own production coordination code, not an
approximation of it.

Every trial in the sweep is reported, including ones that do worse than the established
baseline (assignment=clustering, cluster_threshold=matcher_acceptance=0.80, D88) -- this is a
calibration sweep, not a search for a threshold low enough to force extra links.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from agents.camera_agent import CameraAgent
from agents.matcher import MatcherAgent
from agents.models import CoordinationConfig
from agents.observer import atomic_json
from agents.workspace import TupleCentre
from detection.detector import DetectorConfig, PersonDetector
from reid.appearance import AppearanceSubsequenceScorer, PersonAppearance, compute_camera_bias
from reid.solider import SoliderReID
from tracking.local_tracking import BoTSortAdapter, TrackingConfig

from mtmmc_real_pipeline_eval import iou_matrix_xywh, parse_and_extract

ROOT = Path(__file__).resolve().parent


def run_trial(local_tracks, cameras, assignment, cluster_threshold, matcher_acceptance,
              scorer, gt_by_camera_frame, hypothesis_by_camera_frame, eval_frames, max_iou_distance,
              max_time_gap):
    """One cheap trial: fresh workspace, same tracks/scorer (embedding cache reused),
    swept (assignment, cluster_threshold, matcher_acceptance). Returns (metrics, timing)."""
    t0 = time.perf_counter()
    coordination_config = CoordinationConfig(
        local_acceptance=1.0, review_threshold=0.65, matcher_acceptance=matcher_acceptance,
        ambiguity_margin=0.05, max_time_gap=max_time_gap)
    workspace = TupleCentre()
    agents = []
    for camera in cameras:
        agent = CameraAgent(camera, workspace, coordination=coordination_config, pair_gate=None,
                            similarity_scorer=scorer)
        agents.append(agent)
        for track in local_tracks:
            if track.camera_id == camera:
                agent.receive_track(track)
    for agent in agents:
        agent.compare_tracks()
    for agent in agents:
        agent.refresh_identity_view()
    matcher = MatcherAgent(workspace, scorer, assignment=assignment, cluster_threshold=cluster_threshold)
    matcher.poll()
    for agent in agents:
        agent.consume_matcher_results()
    for agent in agents:
        agent.refresh_identity_view()
    views = workspace.inspect_identity_views()
    if len(views) != len(agents) or any(v.groups != views[0].groups or v.conflicts != views[0].conflicts
            or v.evidence_revision != workspace.identity_revision for v in views):
        raise RuntimeError('Camera identity views did not converge on the current evidence')

    global_id: dict[tuple[int, int], int] = {}
    next_id = 1
    for group in views[0].groups:
        for key in group.members:
            global_id[key] = next_id
        next_id += 1
    all_keys = {track.key for track in local_tracks}
    for key in all_keys - set(global_id):
        global_id[key] = next_id
        next_id += 1

    import motmetrics as mm
    acc = mm.MOTAccumulator(auto_id=False)
    frame_counter = 0
    for camera in cameras:
        for frame in eval_frames:
            gt_rows = gt_by_camera_frame.get((camera, frame), [])
            gt_ids = [person for person, _ in gt_rows]
            gt_boxes = [box for _, box in gt_rows]
            hyp_rows = hypothesis_by_camera_frame.get((camera, frame), [])
            hyp_ids = [global_id[(camera, local_id)] for local_id, _ in hyp_rows]
            hyp_boxes_xyxy = [box for _, box in hyp_rows]
            hyp_boxes = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in hyp_boxes_xyxy]
            dist = iou_matrix_xywh(gt_boxes, hyp_boxes, max_iou=max_iou_distance)
            acc.update(gt_ids, hyp_ids, dist, frameid=frame_counter)
            frame_counter += 1
    metric_host = mm.metrics.create()
    summary = metric_host.compute(acc, metrics=['idf1', 'idp', 'idr', 'mota', 'num_switches',
                                                'num_false_positives', 'num_misses', 'num_fragmentations',
                                                'num_unique_objects'], name='trial')
    metrics_dict = {k: (None if np.isnan(v) else float(v)) for k, v in summary.iloc[0].items()}
    metrics_dict['identity_groups'] = len(views[0].groups)
    return metrics_dict, time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tar', type=Path, required=True)
    parser.add_argument('--scene', default='s01')
    parser.add_argument('--cameras', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6])
    parser.add_argument('--frame-start', type=int, default=0)
    parser.add_argument('--frame-end', type=int, default=3000)
    parser.add_argument('--fps', type=float, default=23.0)
    parser.add_argument('--eval-stride-seconds', type=float, default=0.217391)
    parser.add_argument('--detector-model', required=True)
    parser.add_argument('--detector-confidence', type=float, default=0.4)
    parser.add_argument('--detector-image-size', type=int, default=1280)
    parser.add_argument('--device', default='0')
    parser.add_argument('--tracker-high-threshold', type=float, default=.25)
    parser.add_argument('--tracker-low-threshold', type=float, default=.1)
    parser.add_argument('--tracker-new-track-threshold', type=float, default=.25)
    parser.add_argument('--tracker-lost-buffer-frames', type=int, default=4)
    parser.add_argument('--tracker-match-threshold', type=float, default=.8)
    parser.add_argument('--encoder', choices=['osnet', 'solider'], default='osnet',
                        help="'osnet' is reid/appearance.py's PersonAppearance (D53's MTMMC-finetuned "
                             "checkpoint by default, see --checkpoint); 'solider' is reid/solider.py's "
                             "SoliderReID, a zero-shot MSMT17-pretrained encoder never fine-tuned on "
                             "MTMMC -- see D92 for why this avoids the OSNet identity-leakage risk.")
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/osnet-mtmmc-finetuned.pt')
    parser.add_argument('--assignments', nargs='+', default=['clustering', 'clustering_veto'])
    parser.add_argument('--thresholds', type=float, nargs='+',
                        default=[0.70, 0.75, 0.80, 0.85, 0.90])
    parser.add_argument('--max-iou-distance', type=float, default=.5)
    parser.add_argument('--camera-bias', action='store_true',
                        help='Unsupervised per-camera mean-embedding correction (reid/appearance.py '
                             'compute_camera_bias), uses camera ID only, never identity labels.')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    stride = max(1, round(args.eval_stride_seconds * args.fps))
    eval_frames = list(range(args.frame_start, args.frame_end, stride))
    print(f'{len(eval_frames)} evaluated frames per camera (stride {stride} frames, '
         f'~{stride / args.fps:.2f}s), {len(args.cameras)} cameras -> '
         f'{len(eval_frames) * len(args.cameras)} images', flush=True)

    needed_images = {(camera, frame) for camera in args.cameras for frame in eval_frames}
    gt_by_camera_frame, _ = parse_and_extract(args.tar, args.scene, args.cameras, eval_frames,
                                              needed_images, args.work_dir)

    detector_config = DetectorConfig(model=args.detector_model, confidence=args.detector_confidence,
                                     image_size=args.detector_image_size, device=args.device, augment=False)
    detector = PersonDetector(detector_config, ROOT)
    if args.encoder == 'solider':
        appearance_encoder = SoliderReID(args.checkpoint, args.device)
    else:
        appearance_encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
    tracker_config = TrackingConfig(high_threshold=args.tracker_high_threshold, low_threshold=args.tracker_low_threshold,
                                    new_track_threshold=args.tracker_new_track_threshold,
                                    lost_buffer_frames=args.tracker_lost_buffer_frames,
                                    match_threshold=args.tracker_match_threshold)
    trackers = {camera: BoTSortAdapter(camera, tracker_config, use_appearance=True) for camera in args.cameras}

    hypothesis_by_camera_frame: dict[tuple[int, int], list] = {}
    t0 = time.perf_counter()
    for camera in args.cameras:
        for frame in eval_frames:
            image_path = args.work_dir / f'images/C{camera}/{frame:08d}.png'
            detections, _ = detector.detect(image_path)
            features = appearance_encoder.encode(image_path, detections) if detections else np.zeros((0, 512), np.float32)
            observed = trackers[camera].update(f'{frame:08d}', frame / args.fps, detections, features=features)
            hypothesis_by_camera_frame[(camera, frame)] = [(box.local_track_id, box.bbox) for box in observed]
        print(f'Camera {camera}: tracked {len(eval_frames)} frames, '
             f'{len(trackers[camera].completed_tracks())} local tracks', flush=True)
    print(f'Detection+tracking done in {time.perf_counter()-t0:.1f}s', flush=True)

    local_tracks = []
    for camera, tracker in trackers.items():
        local_tracks.extend(tracker.completed_tracks())
    print(f'{len(local_tracks)} total real per-camera tracks across {len(args.cameras)} cameras', flush=True)

    camera_bias = None
    if args.camera_bias:
        camera_bias = compute_camera_bias(local_tracks, appearance_encoder, args.work_dir)
        print(f'Camera-bias correction: estimated for {len(camera_bias)} cameras', flush=True)
    scorer = AppearanceSubsequenceScorer(appearance_encoder, args.work_dir, camera_bias=camera_bias)
    max_time_gap = (args.frame_end - args.frame_start) / args.fps + 10.

    results = []
    for assignment in args.assignments:
        for threshold in args.thresholds:
            metrics, trial_seconds = run_trial(
                local_tracks, args.cameras, assignment, threshold, threshold,
                scorer, gt_by_camera_frame, hypothesis_by_camera_frame, eval_frames, args.max_iou_distance,
                max_time_gap)
            row = dict(assignment=assignment, cluster_threshold=threshold, matcher_acceptance=threshold,
                      trial_seconds=trial_seconds, **metrics)
            results.append(row)
            print(f'[{assignment} @ {threshold:.2f}] idf1={metrics["idf1"]:.4f} mota={metrics["mota"]:.4f} '
                 f'groups={metrics["identity_groups"]} switches={metrics["num_switches"]:.0f} '
                 f'({trial_seconds:.1f}s)', flush=True)

    results.sort(key=lambda r: -r['idf1'])
    print(json.dumps(results, indent=2), flush=True)
    atomic_json(args.output / 'sweep.json', dict(
        schema_version=1, note=__doc__.strip(), scene=args.scene, cameras=args.cameras,
        frame_start=args.frame_start, frame_end=args.frame_end, eval_stride_seconds=args.eval_stride_seconds,
        detector=asdict(detector_config), local_tracks=len(local_tracks), camera_bias=args.camera_bias,
        results=results, elapsed_seconds=time.perf_counter() - started))


if __name__ == '__main__':
    main()
