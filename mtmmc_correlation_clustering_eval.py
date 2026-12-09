"""Comparative test: this project's clustering Matcher vs the collaborator's correlation-clustering
design (from their separate repository, branch camera_playground, src/threemt/tuple_center/graph.py
and src/threemt/matcher/{matcher,scorer}.py), on identical input -- same 838 GT-oracle tracks, same
MTMMC-finetuned OSNet embeddings (D53), same cached crops as D55/D56. Only the clustering algorithm
differs, so any IDF1/MOTA difference is attributable to that choice alone, not to a different
encoder, different tracks, or different candidate-pair generation.

The collaborator's design (seen directly in their code, not inferred) uses:
  - `correlation_clustering.cluster_correlation_search` (PyPI `correlation-clustering`), operating
    on a signed graph (edge weight >= 0 means "same identity", < 0 means "different"), minimizing
    total disagreement -- unlike this project's average-linkage clustering, it can use negative
    evidence (dissimilar pairs) as an active constraint, not just silently drop them.
  - Edge weight = SCORE_SCALE * cosine_similarity + SCORE_BIAS, with their own defaults
    SCORE_SCALE=1.0, SCORE_BIAS=-0.8 (src/threemt/matcher/matcher.py) -- centering the decision
    boundary at similarity 0.80, which happens to match this project's own cluster_threshold, a
    genuine coincidence that makes this comparison more apples-to-apples, not something tuned
    for this test.

Fairness note: their own deployed system restricts candidate edges via a KNN + time-window index
(src/threemt/tuple_center/candidates.py) before scoring, so correlation clustering normally runs
on a bounded-size subgraph, not the full scene at once. This test instead gives it every
cross-camera pair with a computed similarity (same set this project's own Matcher would have
scored, since max_time_gap was left unrestricted in D55/D56) -- a different, more favorable
regime for the algorithm than its real deployment, flagged explicitly as a limitation, not hidden.

`s` (max assumed cluster count, correlation_clustering's own parameter) is NOT left at the
library's/their own default of 10 -- that assumes far fewer identities than this scene's 121 true
ones and would be a guaranteed-unfair handicap, not a faithful test of the algorithm. Set via
--max-clusters instead, with the value used recorded in run.json.

Development-set result, single run, no seed variation.
"""

import argparse
import json
from pathlib import Path
import tarfile
import time

import networkx as nx
from PIL import Image

from agents.models import LocalTrack, TrackSample
from mtmmc_real_pipeline_eval import iou_matrix_xywh
from reid.appearance import AppearanceSubsequenceScorer, PersonAppearance

ROOT = Path(__file__).resolve().parent


def parse_gt_dense(tar_path: Path, scene: str, cameras: list[int], eval_frames: list[int],
                   image_size: tuple[int, int] = (1920, 1080),
                   include_persons: set[int] | None = None) -> dict[tuple[int, int], list]:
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
    parser.add_argument('--fps', type=float, default=23.0)
    parser.add_argument('--eval-stride-seconds', type=float, default=1.0)
    parser.add_argument('--min-samples-per-track', type=int, default=2)
    parser.add_argument('--max-frames-per-track', type=int, default=8)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/osnet-mtmmc-finetuned.pt')
    parser.add_argument('--device', default='0')
    parser.add_argument('--score-scale', type=float, default=1.0,
                        help="Collaborator's own default (matcher.py SCORE_SCALE).")
    parser.add_argument('--score-bias', type=float, default=-0.8,
                        help="Collaborator's own default (matcher.py SCORE_BIAS) -- decision "
                             "boundary at similarity 0.80.")
    parser.add_argument('--max-clusters', type=int, default=150,
                        help="correlation_clustering's 's' parameter -- NOT the library default "
                             "of 10, which would assume far fewer identities than this scene's "
                             "121 true ones. Strongly affects runtime.")
    parser.add_argument('--cc-max-iter', type=int, default=50, help="correlation_clustering's own default.")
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
    print(f'{len(eval_frames)} evaluated frames per camera, {len(args.cameras)} cameras', flush=True)

    include_persons = set(args.include_persons) if args.include_persons is not None else None
    rows_by_track = parse_gt_dense(args.tar, args.scene, args.cameras, eval_frames,
                                   include_persons=include_persons)
    kept = {key: val for key, val in rows_by_track.items() if len(val) >= args.min_samples_per_track}
    print(f'{len(rows_by_track)} (camera,person) tracks, {len(kept)} with '
         f'>= {args.min_samples_per_track} samples', flush=True)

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
    print(f'Extracted {extracted} new images, reused {len(needed_images) - len(to_extract)} cached', flush=True)

    anon_id: dict[int, dict[int, int]] = {}
    tracks: list[LocalTrack] = []
    labels: dict[tuple[int, int], int] = {}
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

    encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
    scorer = AppearanceSubsequenceScorer(encoder, args.work_dir, max_frames_per_track=args.max_frames_per_track)

    graph_started = time.perf_counter()
    graph = nx.Graph()
    for track in tracks:
        graph.add_node(track.key)
    edges_added, positive, negative = 0, 0, 0
    for i, first in enumerate(tracks):
        for second in tracks[i + 1:]:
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
    print(f'Signed graph built in {time.perf_counter()-graph_started:.1f}s: {graph.number_of_nodes()} nodes, '
         f'{edges_added} edges ({positive} positive, {negative} negative)', flush=True)

    from correlation_clustering.correlation import cluster_correlation_search
    cc_started = time.perf_counter()
    clusters, stats = cluster_correlation_search(graph, s=args.max_clusters, max_iter=args.cc_max_iter)
    cc_seconds = time.perf_counter() - cc_started
    print(f'correlation_clustering done in {cc_seconds:.1f}s: {len(clusters)} clusters, stats={stats}', flush=True)

    global_id: dict[tuple[int, int], int] = {}
    for i, cluster in enumerate(clusters, start=1):
        for key in cluster:
            global_id[key] = i

    import motmetrics as mm
    import numpy as np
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
                                  name='mtmmc_correlation_clustering')
    metrics_dict = {k: (None if np.isnan(v) else float(v)) for k, v in summary.iloc[0].items()}
    print(json.dumps(metrics_dict, indent=2), flush=True)

    metadata = dict(
        schema_version=1, note=__doc__.strip(), scene=args.scene, cameras=args.cameras,
        frame_start=args.frame_start, frame_end=args.frame_end, checkpoint=str(args.checkpoint),
        clustering_algorithm='correlation_clustering (collaborator design, PyPI correlation-clustering)',
        score_scale=args.score_scale, score_bias=args.score_bias, max_clusters_s=args.max_clusters,
        cc_max_iter=args.cc_max_iter, cc_stats=stats, local_tracks=len(tracks), identity_groups=len(clusters),
        graph_edges=edges_added, graph_positive_edges=positive, graph_negative_edges=negative,
        matcher_calls=scorer.calls, cc_seconds=cc_seconds, metrics=metrics_dict,
        elapsed_seconds=time.perf_counter() - started)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
