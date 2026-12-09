"""GT-oracle multi-camera IDF1/MOTA: perfect per-camera detection and tracking (GT boxes used
directly, GT person_id as the camera-local track, no fragmentation), only the real clustering
Matcher's cross-camera identity decisions can introduce error. Unlike D49-D53 (which score with
a pair-level TP/FP count) or D54 (real YOLO/BoT-SORT, which also measures detector/tracker
error), this isolates the Matcher's own contribution while still using the same official
multi-camera IDF1/MOTA metric (py-motmetrics, Ristani et al. 2016 construction) the original
MTMMC paper reports -- a clean, apples-to-apples "how good is just our matching/clustering"
number in the paper's own units, not a claim of matching or beating its real-detector baseline.

Since hypothesis boxes equal GT boxes exactly at every evaluated frame, IoU is always 1 and
MOTP/misses/false-positives collapse to (near) zero by construction -- IDF1/MOTA here measure
almost nothing but cross-camera identity-group correctness (does the Matcher's global ID
assignment agree with the true person_id partition).

Reuses the same building blocks as the other MTMMC scripts in this project: GT parsing
(mtmmc_real_pipeline_eval.py's convention), anonymized LocalTrack construction
(mtmmc_gt_appearance_matching_eval.py's convention), the unmodified CameraAgent/MatcherAgent/
Observer/TupleCentre architecture, the D53 MTMMC-finetuned OSNet encoder, and the same
motmetrics-based scorer as D54 (mtmmc_real_pipeline_eval.py's iou_matrix_xywh, reused directly).

Development-set result. CPU is fine (no detector/tracker inference needed); GPU speeds up the
appearance-encoder embedding pass.
"""

import argparse
import json
from pathlib import Path
import tarfile
import time

from PIL import Image

from agents.camera_agent import CameraAgent
from agents.matcher import MatcherAgent
from agents.models import CoordinationConfig, LocalTrack, TrackSample
from agents.observer import ObserverAgent, atomic_json, snapshot
from agents.workspace import TupleCentre
from mtmmc_real_pipeline_eval import iou_matrix_xywh
from reid.appearance import AppearanceSubsequenceScorer, PersonAppearance

ROOT = Path(__file__).resolve().parent


def parse_gt_dense(tar_path: Path, scene: str, cameras: list[int], eval_frames: list[int],
                   image_size: tuple[int, int] = (1920, 1080),
                   include_persons: set[int] | None = None) -> dict[tuple[int, int], list]:
    """{(camera, person): [(frame, (x,y,w,h)), ...]} restricted to exactly the evaluated
    (subsampled) frames, one row per frame the person is visible in that camera -- this is the
    GT's own real per-camera continuity, not an 8-frame sample; the sample for embeddings is
    taken from this list later, separately from what gets scored.

    `include_persons`, if given, restricts to only those real person_ids -- used to re-run this
    evaluation on only the encoder's held-out test identities (D53's train/test split), after
    D57/D58 found that D55-D57's unrestricted evaluation window included a majority of the
    encoder's own training identities (a real data-leakage concern, not hypothetical)."""
    width_px, height_px = image_size
    wanted_frames = set(eval_frames)
    rows: dict[tuple[int, int], list] = {}
    dropped = 0
    targets = {f'{scene}/c{cam:02d}/gt/gt.txt': cam for cam in cameras}
    with tarfile.open(tar_path, mode='r') as tar:
        for member in tar:
            if member.name not in targets:
                continue
            camera = targets[member.name]
            content = tar.extractfile(member).read().decode('utf-8', errors='replace')
            for line in content.splitlines():
                parts = line.split(',')
                if len(parts) < 6:
                    continue
                frame = int(parts[0])
                if frame not in wanted_frames:
                    continue
                person = int(parts[1])
                if include_persons is not None and person not in include_persons:
                    continue
                left, top, width, height = (float(v) for v in parts[2:6])
                x1, y1, x2, y2 = left, top, left + width, top + height
                if not (max(0, x1) < min(width_px, x2) and max(0, y1) < min(height_px, y2)):
                    dropped += 1
                    continue
                rows.setdefault((camera, person), []).append((frame, (x1, y1, x2, y2)))
    if dropped:
        print(f'parse_gt_dense: dropped {dropped} rows with no visible-area intersection', flush=True)
    return rows


def sample_evenly(items: list, k: int) -> list:
    if len(items) <= k:
        return items
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tar', type=Path, required=True)
    parser.add_argument('--scene', default='s01')
    parser.add_argument('--cameras', type=int, nargs='+', default=list(range(1, 17)))
    parser.add_argument('--frame-start', type=int, default=0)
    parser.add_argument('--frame-end', type=int, default=7362)
    parser.add_argument('--fps', type=float, default=23.0,
                        help='Confirmed from s01/seqinfo.ini (frameRate=23).')
    parser.add_argument('--eval-stride-seconds', type=float, default=1.0)
    parser.add_argument('--min-samples-per-track', type=int, default=2,
                        help='Minimum evaluated-frame appearances to keep a (camera,person) track.')
    parser.add_argument('--max-frames-per-track', type=int, default=8,
                        help='Frames sampled per track for the appearance EMBEDDING only -- every '
                             'evaluated frame is still scored, this only controls encoder cost.')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/osnet-mtmmc-finetuned.pt')
    parser.add_argument('--device', default='0')
    parser.add_argument('--assignment', choices=['independent', 'hungarian', 'clustering', 'clustering_veto'],
                        default='clustering')
    parser.add_argument('--veto-threshold', type=float, default=None,
                        help="'clustering_veto' only; defaults to cluster_threshold if unset.")
    parser.add_argument('--veto-max-time-gap', type=float, default=None,
                        help="'clustering_veto' only; defaults to unrestricted (matches this "
                             "script's own max_time_gap convention) if unset.")
    parser.add_argument('--matcher-acceptance', type=float, default=.80)
    parser.add_argument('--cluster-threshold', type=float, default=None)
    parser.add_argument('--max-time-gap-seconds', type=float, default=None,
                        help='Cross-camera candidate gate on track time separation; default is the '
                             'full evaluated-clip length (unrestricted, same philosophy as D49-D53).')
    parser.add_argument('--max-iou-distance', type=float, default=.5)
    parser.add_argument('--include-persons', type=int, nargs='+', default=None,
                        help='Restrict to only these real person_ids (e.g. the encoder\'s '
                             'held-out test identities) -- for a leakage-free re-run.')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    stride = round(args.fps * args.eval_stride_seconds)
    eval_frames = list(range(args.frame_start, args.frame_end, stride))
    print(f'{len(eval_frames)} evaluated frames per camera (stride {stride} frames), '
         f'{len(args.cameras)} cameras', flush=True)

    include_persons = set(args.include_persons) if args.include_persons is not None else None
    rows_by_track = parse_gt_dense(args.tar, args.scene, args.cameras, eval_frames,
                                   include_persons=include_persons)
    kept = {key: val for key, val in rows_by_track.items() if len(val) >= args.min_samples_per_track}
    print(f'{len(rows_by_track)} (camera,person) tracks in window, {len(kept)} with '
         f'>= {args.min_samples_per_track} evaluated-frame samples', flush=True)

    embedding_sample = {key: sample_evenly(sorted(val), args.max_frames_per_track) for key, val in kept.items()}
    needed_images = {(camera, frame) for (camera, _), picks in embedding_sample.items() for frame, _ in picks}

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
                 if not cached_and_valid(args.work_dir / f'images/C{camera}/{frame:08d}.png')}
    extracted = 0
    if to_extract:
        targets = {f'{args.scene}/c{cam:02d}/rgb/{frame:06d}.jpg': (cam, frame) for cam, frame in to_extract}
        with tarfile.open(args.tar, mode='r') as tar:
            for member in tar:
                if member.name not in targets:
                    continue
                camera, frame = targets[member.name]
                dest = args.work_dir / f'images/C{camera}/{frame:08d}.png'
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source:
                    with Image.open(source) as image:
                        image.convert('RGB').save(dest, format='PNG')
                extracted += 1
    print(f'Extracted {extracted} new embedding-sample images, reused '
         f'{len(needed_images) - len(to_extract)} already cached', flush=True)

    anon_id: dict[int, dict[int, int]] = {}
    tracks, labels = [], {}
    for (camera, person), picks in embedding_sample.items():
        anon_id.setdefault(camera, {})
        local_id = len(anon_id[camera]) + 1
        anon_id[camera][person] = local_id
        samples = tuple(TrackSample(f'{frame:08d}', float(frame), bbox) for frame, bbox in sorted(picks))
        all_frames = kept[(camera, person)]
        start_time, end_time = min(f for f, _ in all_frames), max(f for f, _ in all_frames)
        tracks.append(LocalTrack(camera, local_id, float(start_time), float(end_time),
                                 embedding=None, samples=samples, embedding_kind='unspecified'))
        labels[(camera, local_id)] = person
    print(f'{len(tracks)} anonymized LocalTracks built', flush=True)

    max_gap = args.max_time_gap_seconds if args.max_time_gap_seconds is not None \
        else (args.frame_end - args.frame_start) / args.fps + 10.
    coordination_config = CoordinationConfig(
        local_acceptance=1.0, review_threshold=0.65, matcher_acceptance=args.matcher_acceptance,
        ambiguity_margin=0.05, max_time_gap=max_gap)
    encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
    scorer = AppearanceSubsequenceScorer(encoder, args.work_dir, max_frames_per_track=args.max_frames_per_track)
    cluster_threshold = args.cluster_threshold if args.cluster_threshold is not None else args.matcher_acceptance

    workspace = TupleCentre()
    observer = ObserverAgent(workspace, args.output / 'observer')
    agents = []
    for camera in args.cameras:
        agent = CameraAgent(camera, workspace, coordination=coordination_config, pair_gate=None, similarity_scorer=scorer)
        agents.append(agent)
        for track in tracks:
            if track.camera_id == camera:
                agent.receive_track(track)
        observer.poll(f'Camera {camera}: published GT-perfect MTMMC tracks')
    compare_started = time.perf_counter()
    for agent in agents:
        t0 = time.perf_counter()
        agent.compare_tracks()
        print(f'Camera {agent.camera_id}: compare_tracks done in {time.perf_counter()-t0:.1f}s', flush=True)
    print(f'All cameras compared in {time.perf_counter()-compare_started:.1f}s total', flush=True)
    for agent in agents:
        agent.refresh_identity_view()
    observer.poll('Cameras formed local beliefs from GT-perfect tracks')

    matcher = MatcherAgent(workspace, scorer, assignment=args.assignment, cluster_threshold=cluster_threshold,
                          veto_threshold=args.veto_threshold, veto_max_time_gap=args.veto_max_time_gap)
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
    coordination = snapshot(workspace, 'Final GT-oracle IDF1 workspace')
    atomic_json(args.output / 'workspace.json', coordination)

    global_id: dict[tuple[int, int], int] = {}
    next_id = 1
    for group in views[0].groups:
        for key in group.members:
            global_id[key] = next_id
        next_id += 1
    all_keys = {track.key for track in tracks}
    for key in all_keys - set(global_id):
        global_id[key] = next_id
        next_id += 1

    import motmetrics as mm
    acc = mm.MOTAccumulator(auto_id=False)
    frame_counter = 0
    for camera in args.cameras:
        for frame in eval_frames:
            gt_rows = [(person, bbox) for key, val in kept.items() if key[0] == camera
                      for f, bbox in val if f == frame for person in (key[1],)]
            gt_ids = [p for p, _ in gt_rows]
            gt_boxes = [b for _, b in gt_rows]
            hyp_ids = [global_id[(camera, anon_id[camera][p])] for p in gt_ids
                      if camera in anon_id and p in anon_id[camera]]
            hyp_boxes = [b for p, b in zip(gt_ids, gt_boxes) if camera in anon_id and p in anon_id[camera]]
            dist = iou_matrix_xywh(gt_boxes, hyp_boxes, max_iou=args.max_iou_distance)
            acc.update(gt_ids, hyp_ids, dist, frameid=frame_counter)
            frame_counter += 1

    metric_host = mm.metrics.create()
    summary = metric_host.compute(acc, metrics=['idf1', 'idp', 'idr', 'mota', 'motp', 'num_switches',
                                                'num_false_positives', 'num_misses', 'num_fragmentations',
                                                'num_objects', 'num_predictions', 'num_unique_objects'],
                                  name='mtmmc_gt_oracle')
    import numpy as np
    metrics_dict = {k: (None if np.isnan(v) else float(v)) for k, v in summary.iloc[0].items()}
    print(json.dumps(metrics_dict, indent=2), flush=True)

    metadata = dict(
        schema_version=1, note=__doc__.strip(), scene=args.scene, cameras=args.cameras,
        frame_start=args.frame_start, frame_end=args.frame_end, fps=args.fps,
        eval_stride_seconds=args.eval_stride_seconds, eval_frames_per_camera=len(eval_frames),
        checkpoint=str(args.checkpoint), assignment=args.assignment, cluster_threshold=cluster_threshold,
        veto_threshold=args.veto_threshold, veto_max_time_gap=args.veto_max_time_gap,
        matcher_acceptance=args.matcher_acceptance, max_time_gap_seconds=max_gap,
        max_iou_distance=args.max_iou_distance, local_tracks=len(tracks), identity_groups=len(views[0].groups),
        matcher_calls=scorer.calls, matcher_seconds=matcher_seconds, metrics=metrics_dict,
        elapsed_seconds=time.perf_counter() - started)
    atomic_json(args.output / 'run.json', metadata)


if __name__ == '__main__':
    main()
