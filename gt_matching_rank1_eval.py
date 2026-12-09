"""Rank-1/MRR retrieval evaluation of cross-camera matching signals, isolated from
intra-camera tracking error (oracle GT tracks, same construction as
gt_track_matching_eval.py / docs/research_log.md D34).

Switches from D34's pairwise accept/reject-at-threshold framing (the Matcher's own
0.65/0.80 operating point) to the retrieval framing already validated as the more
informative metric for this signal in docs/research_log.md D28/D29: for each query
track, is its true cross-camera partner the top-ranked candidate by score, not
"does its score clear a fixed threshold". Compares raw appearance (OSNet), per-
camera-bias-corrected appearance, gait (GaitSet) and their z-score fusion.

Single-clip split-half design: D28/D29's leakage-free bias pool used three separate
WILDTRACK clips; those archived clips were deleted in this session's cleanup pass,
leaving only the one default clip this project keeps. Tracks are split in half
(deterministic, by sorted key) into a BIAS-POOL (used only to estimate per-camera
appearance bias) and an EVAL-SET (used only for query/gallery retrieval) so no
track's own embedding ever contributes to its own correction -- the same leakage-
free principle as D28, collapsed into one clip instead of three. This roughly halves
the usable track count and is explicitly a weaker test than D28/D29's cross-clip
design; see the printed report's "limitations" field.

Development-set diagnostic. No claim of validated cross-camera identity recognition.
"""

import argparse
import json
import logging
from pathlib import Path
import time

from gt_track_matching_eval import build_gt_tracks
from agents.observer import atomic_json
from reid.appearance import AppearanceSubsequenceScorer, PersonAppearance, ZScoreFusedScorer, compute_camera_bias
from reid.gait import GaitSetEncoder, GaitSetSubsequenceScorer, SilhouetteConfig, extract_evidence
from tracking.tracking_evaluation import evaluate_tracking

ROOT = Path(__file__).resolve().parent


def split_half(tracks: list, seed_offset: int = 0) -> tuple[list, list]:
    """Deterministic, camera-balanced split. No randomness -- alternate by sort order,
    so the split is reproducible and does not depend on dict/set iteration order."""
    pool, eval_set = [], []
    by_camera: dict[int, list] = {}
    for track in tracks:
        by_camera.setdefault(track.camera_id, []).append(track)
    for camera, camera_tracks in by_camera.items():
        ordered = sorted(camera_tracks, key=lambda t: t.local_track_id)
        for index, track in enumerate(ordered):
            (pool if (index + seed_offset) % 2 == 0 else eval_set).append(track)
    return pool, eval_set


def rank1_mrr(queries: list, gallery: list, scorer, labels: dict) -> dict:
    """One query per camera-1 track with a usable GT label and a true gallery match."""
    ranks, skipped_no_label, skipped_no_gallery_match = [], 0, 0
    details = []
    for query in queries:
        query_label = labels.get((query.camera_id, query.local_track_id))
        if query_label is None:
            skipped_no_label += 1
            continue
        true_match_keys = {(g.camera_id, g.local_track_id) for g in gallery
                           if labels.get((g.camera_id, g.local_track_id)) == query_label}
        if not true_match_keys:
            skipped_no_gallery_match += 1
            continue
        scored = []
        for candidate in gallery:
            score = scorer.score(query, candidate)
            if score is not None:
                scored.append((score, candidate))
        if not scored:
            skipped_no_gallery_match += 1
            continue
        scored.sort(key=lambda item: -item[0])
        rank = next((i + 1 for i, (_, c) in enumerate(scored)
                    if (c.camera_id, c.local_track_id) in true_match_keys), None)
        if rank is None:
            skipped_no_gallery_match += 1
            continue
        ranks.append(rank)
        details.append(dict(query=query.key, rank=rank, top_score=scored[0][0],
                            true_match_score=next(s for s, c in scored if (c.camera_id, c.local_track_id) in true_match_keys)))
    n = len(ranks)
    return dict(n_queries=n, skipped_no_label=skipped_no_label, skipped_no_gallery_match=skipped_no_gallery_match,
               rank1=sum(r == 1 for r in ranks) / n if n else None,
               rank5=sum(r <= 5 for r in ranks) / n if n else None,
               mrr=sum(1 / r for r in ranks) / n if n else None,
               mean_rank=sum(ranks) / n if n else None, details=details)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/tracking_sequence')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/gt_matching_rank1')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/real_pipeline.json')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    settings = json.loads(args.config.read_text())
    silhouette_config = SilhouetteConfig(**settings['silhouette'])
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    manifest = json.loads((args.data / 'manifest.json').read_text())
    frames, cameras = manifest['frames'], manifest['cameras']
    filename_fps = manifest.get('filename_fps', 10)
    tracks, rows, people_per_camera = build_gt_tracks(args.data, cameras, frames, filename_fps)

    tracks, _evidence, _evidence_metadata = extract_evidence(
        tracks, rows, ROOT, args.output, args.device, silhouette_config, gait_normalization=True)
    gait_encoder = GaitSetEncoder(ROOT / settings['gait']['checkpoint'], args.device)
    tracks, gait_metadata = gait_encoder.enrich(tracks, silhouette_config.min_masks, silhouette_config.min_span_seconds)

    evaluation = evaluate_tracking(rows, args.data)
    labels = {(q['camera'], q['track_id']): q['dominant_reference'] for q in evaluation['track_quality']
             if q['matched_samples'] >= 3 and q['purity'] >= .8}

    bias_pool, eval_set = split_half(tracks)
    queries = [t for t in eval_set if t.camera_id == 1]
    gallery = [t for t in eval_set if t.camera_id == 2]

    appearance_encoder = PersonAppearance(ROOT / 'weights/osnet-msmt17.pt', args.device)
    raw_scorer = AppearanceSubsequenceScorer(appearance_encoder, args.data, camera_bias={})
    bias = compute_camera_bias(bias_pool, appearance_encoder, args.data)
    corrected_scorer = AppearanceSubsequenceScorer(appearance_encoder, args.data, camera_bias=bias)
    gait_scorer = GaitSetSubsequenceScorer(gait_encoder, silhouette_config.min_masks)
    fused = ZScoreFusedScorer([corrected_scorer, gait_scorer], combine='max')
    fused.calibrate(bias_pool)

    results = dict(
        raw_appearance=rank1_mrr(queries, gallery, raw_scorer, labels),
        bias_corrected_appearance=rank1_mrr(queries, gallery, corrected_scorer, labels),
        gait=rank1_mrr(queries, gallery, gait_scorer, labels),
        fused_appearance_gait=rank1_mrr(queries, gallery, fused, labels),
    )
    for entry in results.values():
        entry.pop('details', None)

    metadata = dict(
        schema_version=1, note=__doc__.strip(),
        people_per_camera=people_per_camera,
        tracks_total=len(tracks), bias_pool_size=len(bias_pool), eval_set_size=len(eval_set),
        queries_camera1=len(queries), gallery_camera2=len(gallery),
        results=results,
        limitations=('Single-clip split-half bias pool, not D28/D29\'s cross-clip leakage-free design -- the '
                    'archived multi-clip data (dense-buffer20-veto etc.) was deleted in this session\'s cleanup. '
                    'Small query counts (see n_queries per signal); a null result here is weaker evidence than a '
                    'positive one given the sample size.'),
        elapsed_seconds=time.perf_counter() - started)
    atomic_json(args.output / 'run.json', metadata)
    print(json.dumps(metadata, indent=2, default=str), flush=True)


if __name__ == '__main__':
    main()
