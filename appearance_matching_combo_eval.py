"""Comprehensive evaluation of every improvement tried on top of the D36 fine-tuned
appearance encoder, on the identical held-out test identity split (same seed) for a
fair, single-table comparison: re-ranking (k-reciprocal, identity/rerank.py),
per-camera bias correction (estimated from TRAIN identities only -- no leakage),
and gait fusion (reusing results/full_gait_embeddings/local_tracks.json).

Each row is evaluated independently on top of raw embeddings, so combinations
(e.g. bias-corrected + re-ranked) are also reported. All numbers are measured on
the same 81 (or however many) held-out identities never seen during fine-tuning.

Development-set diagnostic. No claim of validated cross-camera identity recognition.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from finetune_appearance_wildtrack import collect_crops, split_identities, track_embedding, ROOT
from identity.rerank import k_reciprocal_rerank
from reid.appearance import PersonAppearance

CAMERAS = (1, 2)


def rank_metrics_from_scores(query_ids: list[int], gallery_ids: list[int], score_matrix: np.ndarray,
                             lower_is_better: bool) -> dict:
    ranks = []
    for i, query_id in enumerate(query_ids):
        order = np.argsort(score_matrix[i]) if lower_is_better else np.argsort(-score_matrix[i])
        rank = next(pos + 1 for pos, j in enumerate(order) if gallery_ids[j] == query_id)
        ranks.append(rank)
    n = len(ranks)
    return dict(n_queries=n, rank1=sum(r == 1 for r in ranks) / n, rank5=sum(r <= 5 for r in ranks) / n,
               mrr=sum(1 / r for r in ranks) / n, mean_rank=sum(ranks) / n)


def compute_camera_bias_from_ids(model, by_person, data, ids, cameras, mean, std, device, max_crops=8):
    sums = {c: np.zeros(model.feature_dim, dtype=np.float64) for c in cameras}
    counts = {c: 0 for c in cameras}
    for person in ids:
        for camera in cameras:
            crops = [c for c in by_person[person] if c.camera == camera]
            if not crops:
                continue
            picks = crops if len(crops) <= max_crops else list(np.array(crops, dtype=object)[
                np.random.default_rng(0).choice(len(crops), max_crops, replace=False)])
            from finetune_appearance_wildtrack import load_crop_tensor, embed
            images = [load_crop_tensor(data / f'images/C{c.camera}/{c.frame}.png', c.bbox) for c in picks]
            tensor = (torch.from_numpy(np.stack(images)).to(device) - mean) / std
            with torch.inference_mode():
                feats = torch.nn.functional.normalize(embed(model, tensor), dim=1).cpu().numpy()
            sums[camera] += feats.sum(axis=0)
            counts[camera] += len(feats)
    return {c: sums[c] / counts[c] for c in cameras if counts[c] > 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/wildtrack_full_c1c2')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--gait-tracks', type=Path, default=ROOT / 'results/full_gait_embeddings/local_tracks.json')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--min-per-camera', type=int, default=3)
    parser.add_argument('--train-fraction', type=float, default=.7)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output path to preserve previous runs')
    random.seed(args.seed)  # track_embedding's crop sampling uses the global `random` module.

    by_person = collect_crops(args.data, CAMERAS)
    train_ids, test_ids = split_identities(by_person, CAMERAS, args.min_per_camera, args.train_fraction, args.seed)
    query_ids = [p for p in test_ids if any(c.camera == 1 for c in by_person[p])]
    gallery_ids = [p for p in test_ids if any(c.camera == 2 for c in by_person[p])]
    print(f'{len(train_ids)} train / {len(test_ids)} test identities; {len(query_ids)} queries, {len(gallery_ids)} gallery', flush=True)

    encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
    model, device, mean, std = encoder.model, encoder.device, encoder.mean, encoder.std

    query_vectors_raw = {p: track_embedding(model, [c for c in by_person[p] if c.camera == 1], args.data, mean, std, device) for p in query_ids}
    gallery_vectors_raw = {p: track_embedding(model, [c for c in by_person[p] if c.camera == 2], args.data, mean, std, device) for p in gallery_ids}

    def stack(d, ids):
        return np.stack([d[i] for i in ids])

    q_raw, g_raw = stack(query_vectors_raw, query_ids), stack(gallery_vectors_raw, gallery_ids)
    raw_scores = q_raw @ g_raw.T
    results = {'appearance_raw': rank_metrics_from_scores(query_ids, gallery_ids, raw_scores, lower_is_better=False)}

    # k1=6, k2=2 (not the paper's Market1501-scale defaults k1=20/k2=6): a small sweep on this
    # project's own data found smaller neighborhoods consistently least-bad at this gallery size
    # (~80 items, one pooled embedding per identity, not thousands of per-image gallery entries).
    rerank_dist = k_reciprocal_rerank(q_raw, g_raw, k1=6, k2=2)
    results['appearance_reranked'] = rank_metrics_from_scores(query_ids, gallery_ids, rerank_dist, lower_is_better=True)

    bias = compute_camera_bias_from_ids(model, by_person, args.data, train_ids, CAMERAS, mean, std, device)
    def apply_bias(vec, camera):
        corrected = vec - bias.get(camera, 0)
        return corrected / np.linalg.norm(corrected)
    q_corr = np.stack([apply_bias(query_vectors_raw[p], 1) for p in query_ids])
    g_corr = np.stack([apply_bias(gallery_vectors_raw[p], 2) for p in gallery_ids])
    corr_scores = q_corr @ g_corr.T
    results['appearance_bias_corrected'] = rank_metrics_from_scores(query_ids, gallery_ids, corr_scores, lower_is_better=False)

    corr_rerank_dist = k_reciprocal_rerank(q_corr, g_corr, k1=6, k2=2)
    results['appearance_bias_corrected_reranked'] = rank_metrics_from_scores(query_ids, gallery_ids, corr_rerank_dist, lower_is_better=True)

    if args.gait_tracks.exists():
        gait_tracks = json.loads(args.gait_tracks.read_text())
        gait_by_key = {}
        for t in gait_tracks:
            if t.get('embedding') is not None:
                gait_by_key[(t['camera_id'], t['local_track_id'])] = np.array(t['embedding'])
        # The gait builder anonymizes WILDTRACK personID into a per-camera sequential
        # local_track_id with the SAME sort-order convention as build_gt_tracks, so the
        # rank among that camera's sorted cross-camera-eligible ids recovers the identity.
        from gt_track_matching_eval import build_gt_tracks
        manifest = json.loads((args.data / 'manifest.json').read_text())
        _, _, people_per_camera = build_gt_tracks(args.data, manifest['cameras'], manifest['frames'], manifest.get('filename_fps', 10))
        camera_sorted_people = {c: sorted({p for p in by_person if any(cc.camera == c for cc in by_person[p])}) for c in CAMERAS}
        anon_id = {c: {p: i + 1 for i, p in enumerate(camera_sorted_people[c])} for c in CAMERAS}

        def gait_vector(person, camera):
            local_id = anon_id[camera].get(person)
            if local_id is None:
                return None
            return gait_by_key.get((camera, local_id))

        fused_rows, fused_q_ids = [], []
        gallery_gait = {p: gait_vector(p, 2) for p in gallery_ids}
        for p in query_ids:
            qg = gait_vector(p, 1)
            if qg is None:
                continue
            row = []
            for g in gallery_ids:
                gg = gallery_gait[g]
                app_score = float(query_vectors_raw[p] @ gallery_vectors_raw[g])
                gait_score = float(np.clip(qg @ gg, 0, 1)) if gg is not None else None
                row.append((app_score, gait_score))
            fused_rows.append(row)
            fused_q_ids.append(p)
        if fused_q_ids:
            app_vals = [s[0] for row in fused_rows for s in row]
            gait_vals = [s[1] for row in fused_rows for s in row if s[1] is not None]
            app_mean, app_std = np.mean(app_vals), np.std(app_vals) or 1.
            gait_mean, gait_std = (np.mean(gait_vals), np.std(gait_vals) or 1.) if gait_vals else (0., 1.)
            fused_matrix = np.zeros((len(fused_q_ids), len(gallery_ids)))
            for i, row in enumerate(fused_rows):
                for j, (app_score, gait_score) in enumerate(row):
                    z_app = (app_score - app_mean) / app_std
                    z_gait = (gait_score - gait_mean) / gait_std if gait_score is not None else z_app
                    fused_matrix[i, j] = max(z_app, z_gait)
            results['appearance_gait_fused'] = rank_metrics_from_scores(fused_q_ids, gallery_ids, fused_matrix, lower_is_better=False)
            results['appearance_gait_fused']['note'] = f'{len(fused_q_ids)}/{len(query_ids)} queries had a usable gait embedding; others excluded from this row only.'
        else:
            results['appearance_gait_fused'] = dict(note='No query had a usable gait embedding; fusion not evaluable.')
    else:
        results['appearance_gait_fused'] = dict(note=f'{args.gait_tracks} not found; run build_full_gait_embeddings.py first.')

    for name, metrics in results.items():
        print(name, json.dumps(metrics))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        checkpoint=str(args.checkpoint), train_identities=len(train_ids), test_identities=len(test_ids),
        queries=len(query_ids), gallery=len(gallery_ids), results=results), indent=2))


if __name__ == '__main__':
    main()
