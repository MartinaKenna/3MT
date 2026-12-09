"""Test global one-to-one (Hungarian) assignment as an alternative to the Matcher's
independent pairwise accept/reject, on the same oracle-tracking GT tracks and
fine-tuned appearance encoder as D42. Literature-motivated (2024 AI City Challenge
papers consistently pair geometric/appearance affinity with Hungarian assignment
rather than independent thresholding -- see docs/research_log.md's web-search notes
around D37-D38).

Computes the FULL pairwise score matrix between every camera-1 and camera-2 track
with a usable embedding (not gated by the local review threshold the live Matcher
uses), solves scipy's linear_sum_assignment to maximize total similarity under a
one-track-per-match constraint, then applies a score floor so a track with no good
match is left unmatched rather than forced onto its least-bad option.

Held-out identities only (D42's lesson); the floor is swept only on the held-out
set itself for this diagnostic -- report this as a limitation, not a calibrated
operating point (an honest floor would need a separate dev pool, as D42's threshold
calibration used).

Development-set diagnostic. No claim of validated cross-camera identity recognition.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from finetune_appearance_wildtrack import collect_crops, split_identities, ROOT
from gt_track_matching_eval import build_gt_tracks
from reid.appearance import AppearanceSubsequenceScorer, PersonAppearance
from tracking.tracking_evaluation import evaluate_tracking


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/tracking_sequence')
    parser.add_argument('--full-data', type=Path, default=ROOT / 'data/wildtrack_full_c1c2')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/osnet-wildtrack-finetuned-v2.pt')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    by_person = collect_crops(args.full_data, (1, 2))
    _, test_ids = split_identities(by_person, (1, 2), 3, .7, 0)
    test_set = set(test_ids)

    import json
    manifest = json.loads((args.data / 'manifest.json').read_text())
    frames, cameras = manifest['frames'], manifest['cameras']
    filename_fps = manifest.get('filename_fps', 10)
    tracks, rows, people_per_camera = build_gt_tracks(args.data, cameras, frames, filename_fps)

    evaluation = evaluate_tracking(rows, args.data)
    labels = {(q['camera'], q['track_id']): q['dominant_reference'] for q in evaluation['track_quality']
             if q['matched_samples'] >= 3 and q['purity'] >= .8}

    cam1_tracks = [t for t in tracks if t.camera_id == 1]
    cam2_tracks = [t for t in tracks if t.camera_id == 2]
    n1, n2 = len(cam1_tracks), len(cam2_tracks)

    cache_path = ROOT / 'results/hungarian_eval_score_matrix_cache.npy'
    if cache_path.exists():
        score_matrix = np.load(cache_path)
        print(f'Loaded cached score matrix from {cache_path} (delete it to force recompute)', flush=True)
    else:
        encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
        scorer = AppearanceSubsequenceScorer(encoder, args.data)
        score_matrix = np.full((n1, n2), np.nan)
        for i, t1 in enumerate(cam1_tracks):
            for j, t2 in enumerate(cam2_tracks):
                score = scorer.score(t1, t2)
                if score is not None:
                    score_matrix[i, j] = score
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, score_matrix)
    valid = ~np.isnan(score_matrix)
    print(f'{n1} camera-1 tracks x {n2} camera-2 tracks, {valid.sum()} scored pairs', flush=True)

    # Hungarian maximizes by minimizing -score; pad missing entries with a very low score
    # so the solver avoids them unless forced (more candidates than matches on one side).
    cost = np.where(valid, -score_matrix, 1e6)
    row_ind, col_ind = linear_sum_assignment(cost)

    def true_pair(t1, t2):
        ref1, ref2 = labels.get((1, t1.local_track_id)), labels.get((2, t2.local_track_id))
        return ref1 is not None and ref1 == ref2, ref1, ref2

    # True cross-camera pairs among held-out identities, restricted to pairs where
    # BOTH tracks are even in cam1_tracks/cam2_tracks with a usable embedding (the
    # funnel this Hungarian step can possibly reach).
    by_ref = {}
    for i, t in enumerate(cam1_tracks):
        ref = labels.get((1, t.local_track_id))
        if ref in test_set:
            by_ref.setdefault(ref, {})['cam1'] = i
    for j, t in enumerate(cam2_tracks):
        ref = labels.get((2, t.local_track_id))
        if ref in test_set:
            by_ref.setdefault(ref, {})['cam2'] = j
    true_pairs_heldout = {ref: v for ref, v in by_ref.items() if 'cam1' in v and 'cam2' in v}
    print(f'{len(true_pairs_heldout)} true cross-camera pairs among held-out identities with usable embeddings', flush=True)

    # Precision/recall must be computed over the full held-out sub-matrix (every held-out
    # track in each camera, including ones with NO true partner in the other camera --
    # those are exactly the distractors a real false-link count needs to include), not
    # just the true-pair cells. Restricting to true-pair cells only tells you recall, and
    # recall is tautologically >= for independent thresholding since Hungarian is that same
    # rule plus a one-to-one constraint -- it can only drop or hold recall, never raise it.
    # The real question Hungarian is meant to answer is whether that constraint also cuts
    # false links at matched recall, which requires counting false positives too.
    heldout_cam1 = [i for i, t in enumerate(cam1_tracks) if labels.get((1, t.local_track_id)) in test_set]
    heldout_cam2 = [j for j, t in enumerate(cam2_tracks) if labels.get((2, t.local_track_id)) in test_set]
    ref1 = {i: labels.get((1, cam1_tracks[i].local_track_id)) for i in heldout_cam1}
    ref2 = {j: labels.get((2, cam2_tracks[j].local_track_id)) for j in heldout_cam2}
    print(f'{len(heldout_cam1)} held-out camera-1 tracks x {len(heldout_cam2)} held-out camera-2 tracks '
         f'(distractor pool for precision)', flush=True)

    assignment = {i: j for i, j in zip(row_ind, col_ind) if valid[i, j]}

    def pr(pairs):
        tp = sum(1 for i, j in pairs if ref1[i] == ref2[j])
        fp = len(pairs) - tp
        return tp, fp

    for floor in (0.0, 0.70, 0.75, 0.78, 0.80):
        hungarian_pairs = [(i, j) for i, j in assignment.items()
                          if i in ref1 and j in ref2 and score_matrix[i, j] >= floor]
        tp, fp = pr(hungarian_pairs)
        print(f'floor={floor}: Hungarian on held-out sub-matrix: TP={tp}/{len(true_pairs_heldout)} FP={fp}', flush=True)

    for floor in (0.70, 0.75, 0.78, 0.80):
        independent_pairs = [(i, j) for i in heldout_cam1 for j in heldout_cam2
                             if valid[i, j] and score_matrix[i, j] >= floor]
        tp, fp = pr(independent_pairs)
        print(f'floor={floor}: independent threshold on held-out sub-matrix (no Hungarian): '
             f'TP={tp}/{len(true_pairs_heldout)} FP={fp}', flush=True)

    # Ablation: does the recall loss vs 13/13 come from the one-to-one constraint itself,
    # or from competition with the other 40 non-held-out tracks in the full 53x47 matrix
    # (a spurious high-scoring confusor elsewhere stealing a true pair's assignment slot)?
    # Re-run Hungarian restricted to ONLY the 13x13 held-out sub-matrix to isolate this.
    sub_score = score_matrix[np.ix_(heldout_cam1, heldout_cam2)]
    sub_valid = valid[np.ix_(heldout_cam1, heldout_cam2)]
    sub_cost = np.where(sub_valid, -sub_score, 1e6)
    sub_row, sub_col = linear_sum_assignment(sub_cost)
    sub_assignment = {heldout_cam1[r]: heldout_cam2[c] for r, c in zip(sub_row, sub_col) if sub_valid[r, c]}
    for floor in (0.0, 0.70, 0.75, 0.78, 0.80):
        pairs = [(i, j) for i, j in sub_assignment.items() if score_matrix[i, j] >= floor]
        tp, fp = pr(pairs)
        print(f'floor={floor}: Hungarian restricted to 13x13 held-out-only sub-matrix '
             f'(isolates one-to-one cost from external competition): TP={tp}/{len(true_pairs_heldout)} FP={fp}', flush=True)


if __name__ == '__main__':
    main()
