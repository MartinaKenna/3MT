"""WILDTRACK ground-plane identity evaluation for fused multi-camera tracks.

Uses annotation positions only after identity hypotheses are finalized. GT/pred
assignments use a one-meter world-plane gate as in recent WILDTRACK tracking
papers. This is a project evaluator, not the authors' official code.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from geometry import ground_position, inside_grid


def _assignment(cost: np.ndarray) -> list[int]:
    try:
        import lap
    except ImportError as exc:
        raise RuntimeError('Install the tracking extras: pip install -r requirements-tracking.txt') from exc
    _, assignment, _ = lap.lapjv(cost, extend_cost=False)
    return list(map(int, assignment))


def _frame_matches(gt: dict[int, np.ndarray], predictions: dict[str, np.ndarray], threshold_m: float):
    gt_ids, pred_ids = sorted(gt), sorted(predictions)
    g, p = len(gt_ids), len(pred_ids)
    size = g + p
    if size == 0:
        return []
    cost = np.zeros((size, size), dtype=np.float64)
    cost[:g, :p] = threshold_m + 1.0
    for i, gid in enumerate(gt_ids):
        for j, pid in enumerate(pred_ids):
            distance = float(np.linalg.norm(gt[gid] - predictions[pid]))
            if distance <= threshold_m:
                cost[i, j] = distance
    # A valid match is cheaper than leaving both endpoints unmatched.
    cost[:g, p:] = (threshold_m + 1.0) / 2.0
    cost[g:, :p] = (threshold_m + 1.0) / 2.0
    assignment = _assignment(cost)
    return [(gt_ids[i], pred_ids[j]) for i, j in enumerate(assignment[:g])
            if j < p and cost[i, j] <= threshold_m]


def evaluate_wildtrack_idf1(local_tracks: list[dict], rows: list[dict],
                            identity_groups: list[dict], annotation_dir: Path,
                            threshold_m: float = 1.0) -> dict:
    """Evaluate track IDs on annotated instants after fusing member-camera points."""
    if threshold_m <= 0:
        raise ValueError('threshold_m must be positive')
    key_to_identity = {}
    for group in identity_groups:
        for key in group['members']:
            key_to_identity[tuple(map(int, key))] = str(group['identity_id'])
    points = defaultdict(dict)
    for track in local_tracks:
        key = (int(track['camera_id']), int(track['local_track_id']))
        identity = key_to_identity.get(key, f'LOCAL-C{key[0]}-T{key[1]}')
        for sample in track['samples']:
            xy = sample.get('ground_xy')
            if xy is not None and inside_grid(tuple(xy)):
                points[(str(sample['frame_id']), identity)].setdefault(key, []).append(np.asarray(xy, dtype=float))
    by_frame = defaultdict(dict)
    for (frame, identity), tracks_points in points.items():
        values = [point for samples in tracks_points.values() for point in samples]
        if values:
            by_frame[frame][identity] = np.median(np.stack(values), axis=0)

    gt_total = pred_total = detection_tp = frame_count = 0
    identity_counts = Counter()
    frame_rows = []
    for annotation_path in sorted(annotation_dir.glob('*.json')):
        frame = annotation_path.stem
        records = json.loads(annotation_path.read_text(encoding='utf-8'))
        ground_truth = {int(row['personID']): np.asarray(ground_position(int(row['positionID'])), dtype=float)
                        for row in records}
        predictions = by_frame.get(frame, {})
        matches = _frame_matches(ground_truth, predictions, threshold_m)
        gt_total += len(ground_truth)
        pred_total += len(predictions)
        detection_tp += len(matches)
        frame_count += 1
        for gt_id, pred_id in matches:
            identity_counts[(gt_id, pred_id)] += 1
        frame_rows.append({'frame': frame, 'ground_truth': len(ground_truth),
                           'predictions': len(predictions), 'matches': len(matches)})

    gt_ids = sorted({gt for gt, _ in identity_counts})
    pred_ids = sorted({pred for _, pred in identity_counts})
    if gt_ids and pred_ids:
        size = max(len(gt_ids), len(pred_ids))
        matrix = np.zeros((size, size), dtype=np.float64)
        gt_index = {key: i for i, key in enumerate(gt_ids)}
        pred_index = {key: i for i, key in enumerate(pred_ids)}
        for (gt_id, pred_id), count in identity_counts.items():
            matrix[gt_index[gt_id], pred_index[pred_id]] = count
        assignment = _assignment(float(matrix.max()) - matrix)
        idtp = int(sum(matrix[i, j] for i, j in enumerate(assignment) if j < len(pred_ids)))
    else:
        idtp = 0
    idfp, idfn = pred_total - idtp, gt_total - idtp
    denominator = 2 * idtp + idfp + idfn
    return {
        'metric': 'ground-plane IDF1 (project implementation)',
        'ground_plane_distance_threshold_m': threshold_m,
        'annotated_frames': frame_count,
        'ground_truth_detections': gt_total,
        'predicted_global_detections': pred_total,
        'ground_plane_matches': detection_tp,
        'detection_precision': detection_tp / pred_total if pred_total else None,
        'detection_recall': detection_tp / gt_total if gt_total else None,
        'detection_f1': 2 * detection_tp / (gt_total + pred_total) if gt_total + pred_total else None,
        'IDTP': idtp, 'IDFP': idfp, 'IDFN': idfn,
        'IDF1': 2 * idtp / denominator if denominator else None,
        'frames': frame_rows,
        'protocol_note': ('GT positions are decoded from WILDTRACK positionID. Per-camera predicted footpoints '
                          'belonging to one agent-resolved identity are median-fused at each timestamp. '
                          'A one-to-one assignment uses a 1 m gate, followed by global identity assignment. '
                          'This follows the ground-plane thresholding idea used by WILDTRACK tracking papers, '
                          'but is not claimed to reproduce their official evaluator exactly.'),
    }


