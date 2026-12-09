"""Real detection + real per-camera tracking + this project's existing clustering Matcher,
evaluated with the actual IDF1/MOTA multi-camera tracking metric (via py-motmetrics), on MTMMC.

This closes the remaining gap between this project's GT-oracle diagnostics (D49-D53, which
start from perfect ground-truth boxes, not real detections) and what a system actually has to
do: detect people (YOLO, detection/detector.py), track them per camera (BoT-SORT,
tracking/local_tracking.py, with per-detection appearance features from the MTMMC-finetuned
OSNet encoder, D53), resolve cross-camera identity with the real CameraAgent/MatcherAgent/
Observer/TupleCentre architecture (clustering assignment, same as D51-D53), and only then score
the result -- with the standard multi-target multi-camera tracking metric the field actually
uses (IDF1/MOTA/IDP/IDR), not a GT-oracle pair-level TP/FP count.

Multi-camera IDF1/MOTA, same construction as Ristani et al. 2016 ("Performance Measures and a
Data Set for Multi-Target, Multi-Camera Tracking", the measure the MTMMC paper itself reports):
every (camera, evaluated frame) is accumulated into ONE py-motmetrics MOTAccumulator with a
globally unique, monotonically increasing frame counter (not reset per camera), so a single
global identity-aware bipartite matching is computed jointly across the whole scenario -- this
is what makes IDF1 a genuine multi-camera measure rather than per-camera numbers averaged
after the fact. Hypothesis identity is this project's own Matcher-resolved global ID: a track
left unlinked by the Matcher keeps its own singleton global ID (a real, not hidden, penalty).

py-motmetrics' own `distances.iou_matrix` calls `numpy.asfarray`, removed in NumPy 2.0; this
module reimplements the identical IoU-distance convention (NaN above the configured max-IoU
threshold, i.e. "never a valid match") so only that one incompatible helper is replaced, not
the accumulator or metric computation, which are unmodified py-motmetrics.

Evaluated at ~1 FPS (MTMMC's own `seqinfo.ini` confirms scene s01's native rate is 23 fps --
replacing D52's "unvalidated frame rate assumption" with a confirmed one), on scene s01 only
(RGB only, no thermal fusion, no camera calibration/geometric gate -- none exists for MTMMC in
this project, D52). Not a claim of matching or beating the original MTMMC paper's reported
41.6-43.5 IDF1 (averaged over several held-out validation scenarios with their own detector/
tracker/Re-ID stack): this is this project's own single-scenario measurement with its own
stack, following the same metric definition and a comparable (not identical) protocol.

Development-set result. GPU strongly recommended for the detection+encoding pass.
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import tarfile
import time

import numpy as np
from PIL import Image

from agents.camera_agent import CameraAgent
from agents.matcher import MatcherAgent
from agents.models import CoordinationConfig, LocalTrack
from agents.observer import ObserverAgent, atomic_json, snapshot
from agents.workspace import TupleCentre
from detection.detector import DetectorConfig, PersonDetector
from reid.appearance import AppearanceSubsequenceScorer, PersonAppearance
from tracking.local_tracking import BoTSortAdapter, TrackingConfig

ROOT = Path(__file__).resolve().parent


def iou_matrix_xywh(gt: list, hyp: list, max_iou: float = .5) -> np.ndarray:
    """Same convention as motmetrics.distances.iou_matrix (1-IoU, NaN above max_iou threshold
    -- i.e. never a valid match), reimplemented because that function calls the NumPy-2.0-
    removed `np.asfarray`. Boxes are (x, y, w, h), the MOT-Challenge/motmetrics convention."""
    gt_arr, hyp_arr = np.asarray(gt, dtype=float), np.asarray(hyp, dtype=float)
    if len(gt_arr) == 0 or len(hyp_arr) == 0:
        return np.full((len(gt_arr), len(hyp_arr)), np.nan)
    gx1, gy1 = gt_arr[:, 0], gt_arr[:, 1]
    gx2, gy2 = gx1 + gt_arr[:, 2], gy1 + gt_arr[:, 3]
    hx1, hy1 = hyp_arr[:, 0], hyp_arr[:, 1]
    hx2, hy2 = hx1 + hyp_arr[:, 2], hy1 + hyp_arr[:, 3]
    ix1, iy1 = np.maximum(gx1[:, None], hx1[None, :]), np.maximum(gy1[:, None], hy1[None, :])
    ix2, iy2 = np.minimum(gx2[:, None], hx2[None, :]), np.minimum(gy2[:, None], hy2[None, :])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_g = (gx2 - gx1) * (gy2 - gy1)
    area_h = (hx2 - hx1) * (hy2 - hy1)
    union = area_g[:, None] + area_h[None, :] - inter
    iou = np.where(union > 0, inter / np.where(union > 0, union, 1.), 0.)
    dist = 1. - iou
    dist[iou < 1. - max_iou] = np.nan
    return dist


def parse_and_extract(tar_path: Path, scene: str, cameras: list[int], frames: list[int],
                      needed_images: set[tuple[int, int]], work_dir: Path,
                      image_size: tuple[int, int] = (1920, 1080)
                      ) -> tuple[dict[tuple[int, int], list], int]:
    """One single sequential pass over the (very large, 235k-member) tar instead of two: GT
    parsing and image extraction each used to scan the whole archive independently, doubling
    the I/O cost for no reason. Under normal node load this barely mattered; under heavy
    contention from other users' jobs on a shared cluster node (confirmed via this project's
    own `ps` diagnosis -- the process sits in D-state, disk-wait, for many real minutes per
    scan), halving the number of full-archive scans is a real, not cosmetic, fix.

    Returns ({(camera, frame): [(person_id, (x,y,w,h)), ...]} restricted to exactly the
    requested frames, and a count of newly extracted images)."""
    width_px, height_px = image_size
    wanted_frames = set(frames)
    rows: dict[tuple[int, int], list] = {}
    dropped = 0
    gt_targets = {f'{scene}/c{cam:02d}/gt/gt.txt': cam for cam in cameras}

    def cached_and_valid(path: Path) -> bool:
        if not path.exists() or path.stat().st_size == 0:
            return False
        try:
            with Image.open(path) as probe:
                probe.load()
            return True
        except OSError:
            return False

    to_extract = {(camera, frame) for camera, frame in needed_images
                 if not cached_and_valid(work_dir / f'images/C{camera}/{frame:08d}.png')}
    image_targets = {f'{scene}/c{cam:02d}/rgb/{frame:06d}.jpg': (cam, frame) for cam, frame in to_extract}
    extracted = 0
    with tarfile.open(tar_path, mode='r') as tar:
        for member in tar:
            if member.name in gt_targets:
                camera = gt_targets[member.name]
                content = tar.extractfile(member).read().decode('utf-8', errors='replace')
                for line in content.splitlines():
                    parts = line.split(',')
                    if len(parts) < 6:
                        continue
                    frame = int(parts[0])
                    if frame not in wanted_frames:
                        continue
                    person = int(parts[1])
                    left, top, width, height = (float(v) for v in parts[2:6])
                    x1, y1, x2, y2 = left, top, left + width, top + height
                    if not (max(0, x1) < min(width_px, x2) and max(0, y1) < min(height_px, y2)):
                        dropped += 1
                        continue
                    rows.setdefault((camera, frame), []).append((person, (left, top, width, height)))
            elif member.name in image_targets:
                camera, frame = image_targets[member.name]
                dest = work_dir / f'images/C{camera}/{frame:08d}.png'
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source:
                    with Image.open(source) as image:
                        image.convert('RGB').save(dest, format='PNG')
                extracted += 1
    if dropped:
        print(f'parse_and_extract: dropped {dropped} GT rows with no visible-area intersection', flush=True)
    print(f'parse_and_extract: extracted {extracted} new images, reused {len(needed_images) - len(to_extract)} '
         f'already cached', flush=True)
    return rows, extracted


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
    parser.add_argument('--detector-augment', action='store_true',
                        help='Test-time augmentation (multi-scale+flip, D68): a real single-image '
                             'recall gain, not yet confirmed at this tracking level.')
    parser.add_argument('--device', default='0')
    parser.add_argument('--tracker-high-threshold', type=float, default=.25)
    parser.add_argument('--tracker-low-threshold', type=float, default=.1)
    parser.add_argument('--tracker-new-track-threshold', type=float, default=.25)
    parser.add_argument('--tracker-lost-buffer-frames', type=int, default=4)
    parser.add_argument('--tracker-match-threshold', type=float, default=.8)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/osnet-mtmmc-finetuned.pt')
    parser.add_argument('--assignment', choices=['independent', 'hungarian', 'clustering', 'clustering_veto'], default='clustering')
    parser.add_argument('--matcher-acceptance', type=float, default=.80)
    parser.add_argument('--cluster-threshold', type=float, default=None)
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
                                     image_size=args.detector_image_size, device=args.device,
                                     augment=args.detector_augment)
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

    coordination_config = CoordinationConfig(
        local_acceptance=1.0, review_threshold=0.65, matcher_acceptance=args.matcher_acceptance,
        ambiguity_margin=0.05, max_time_gap=(args.frame_end - args.frame_start) / args.fps + 10.)
    scorer = AppearanceSubsequenceScorer(appearance_encoder, args.work_dir)
    cluster_threshold = args.cluster_threshold if args.cluster_threshold is not None else args.matcher_acceptance

    workspace = TupleCentre()
    observer = ObserverAgent(workspace, args.output / 'observer')
    agents = []
    for camera in args.cameras:
        agent = CameraAgent(camera, workspace, coordination=coordination_config, pair_gate=None, similarity_scorer=scorer)
        agents.append(agent)
        for track in local_tracks:
            if track.camera_id == camera:
                agent.receive_track(track)
        observer.poll(f'Camera {camera}: published real detected+tracked MTMMC tracks')
    compare_started = time.perf_counter()
    for agent in agents:
        t0 = time.perf_counter()
        agent.compare_tracks()
        print(f'Camera {agent.camera_id}: compare_tracks done in {time.perf_counter()-t0:.1f}s, '
             f'{len(scorer._cache)} track embeddings cached so far', flush=True)
    print(f'All cameras compared in {time.perf_counter()-compare_started:.1f}s total', flush=True)
    for agent in agents:
        agent.refresh_identity_view()
    observer.poll('Cameras formed local beliefs from real tracks (MTMMC-finetuned encoder)')

    matcher = MatcherAgent(workspace, scorer, assignment=args.assignment, cluster_threshold=cluster_threshold)
    matcher_started = time.perf_counter()
    matcher.poll()
    matcher_seconds = time.perf_counter() - matcher_started
    print(f'Matcher poll() done in {matcher_seconds:.1f}s', flush=True)
    observer.poll('Matcher scored every requested pair')
    for agent in agents:
        agent.consume_matcher_results()
    for agent in agents:
        agent.refresh_identity_view()
    observer.poll('All cameras refreshed identity hypotheses')
    views = workspace.inspect_identity_views()
    if len(views) != len(agents) or any(v.groups != views[0].groups or v.conflicts != views[0].conflicts
            or v.evidence_revision != workspace.identity_revision for v in views):
        raise RuntimeError('Camera identity views did not converge on the current evidence')
    coordination = snapshot(workspace, 'Final real MTMMC pipeline workspace')
    atomic_json(args.output / 'workspace.json', coordination)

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
    singleton_count = sum(1 for key in all_keys if key not in {k for group in views[0].groups for k in group.members})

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
                                  name='mtmmc_real_pipeline')
    metrics_dict = {k: (None if np.isnan(v) else float(v)) for k, v in summary.iloc[0].items()}
    print(json.dumps(metrics_dict, indent=2), flush=True)

    metadata = dict(
        schema_version=1, note=__doc__.strip(), scene=args.scene, cameras=args.cameras,
        frame_start=args.frame_start, frame_end=args.frame_end, fps=args.fps,
        eval_stride_seconds=args.eval_stride_seconds, eval_frames_per_camera=len(eval_frames),
        total_evaluated_images=len(eval_frames) * len(args.cameras),
        detector=asdict(detector_config), tracker=asdict(tracker_config),
        checkpoint=str(args.checkpoint), assignment=args.assignment, cluster_threshold=cluster_threshold,
        matcher_acceptance=args.matcher_acceptance, max_iou_distance=args.max_iou_distance,
        local_tracks=len(local_tracks), identity_groups=len(views[0].groups), singleton_tracks=singleton_count,
        matcher_calls=scorer.calls, matcher_seconds=matcher_seconds,
        detection_seconds=detection_seconds, tracking_seconds=tracking_seconds,
        metrics=metrics_dict, elapsed_seconds=time.perf_counter() - started)
    atomic_json(args.output / 'run.json', metadata)


if __name__ == '__main__':
    main()
