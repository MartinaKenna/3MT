"""Closer-to-official CrowdHuman evaluation metrics: AP, log-average miss rate (MR^-2),
and the Jaccard Index (JI) from the CrowdHuman paper (Shao et al. 2018), applied to
this project's own DIoU-NMS-vs-baseline comparison (docs/research_log.md E14/E17/E21/
E22). This is a faithful-effort reimplementation from the published definitions, not a
byte-for-byte port of the official devkit (https://github.com/megvii-model/CrowdDetection
/ https://github.com/Purkialo/CrowdDet's evaluation scripts) -- it has NOT been checked
against the official code's numerical output on a shared reference case, and this
limitation must be stated wherever these numbers are reported.

- AP: 101-point interpolated average precision at IoU>=0.5, greedy confidence-ordered
  one-to-one matching, predictions overlapping an ignore region (IoA>=0.5) excluded from
  both TP and FP (standard CrowdHuman ignore handling). This matches, and reuses the
  matching logic of, evaluate_crowd_pilot.score_image.
- MR^-2: the standard Caltech/CrowdHuman log-average miss rate, evaluated at 9
  reference points log-spaced from 1e-2 to 1e0 false positives per image (the
  established reference set for this metric, NOT the {0.1,1,2,4,8} set used by this
  project's own `recall_at_fppi` diagnostic elsewhere).
- JI: for each image, at a given confidence threshold, computes MAXIMUM-CARDINALITY
  bipartite matching (not just greedy) between predictions and GT boxes at IoU>=0.5,
  ignoring predictions that overlap an ignore region; JI = matched / (matched + FP + FN).
  Reported as best-JI over a threshold sweep (the paper's "JI score"), matching the
  common convention of searching for the threshold that maximizes JI.
"""
import numpy as np


def overlaps(a, b, ioa=False):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    inter = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).prod(-1)
    area = np.maximum(0, a[:, 2:] - a[:, :2]).prod(-1)[:, None]
    denom = area if ioa else area + np.maximum(0, b[:, 2:] - b[:, :2]).prod(-1)[None, :] - inter
    return inter / np.maximum(denom, 1e-9)


def clipped_predictions(row, confidence):
    size = row.get('image_size', 640)
    return sorted([np.clip(p[:4], 0, size).tolist() + p[4:] for p in row['predictions'] if p[4] >= confidence],
                  key=lambda p: -p[4])


def greedy_outcomes(row, confidence):
    """Same matching rule as evaluate_crowd_pilot.score_image: confidence-ordered greedy,
    one-to-one, ignore-region-aware. Returns per-prediction (score, is_tp) plus counts."""
    predictions = clipped_predictions(row, confidence)
    full = row['full']
    used = set()
    outcomes = []
    matrix = overlaps([p[:4] for p in predictions], full)
    ignore = overlaps([p[:4] for p in predictions], row['ignore'], True)
    for i, p in enumerate(predictions):
        candidates = [j for j in range(len(full)) if j not in used and matrix[i, j] >= .5]
        if candidates:
            j = max(candidates, key=lambda j: matrix[i, j])
            used.add(j)
            outcomes.append((p[4], 1))
        elif ignore.shape[1] and ignore[i].max() > .5:
            continue  # ignored prediction: not TP, not FP
        else:
            outcomes.append((p[4], 0))
    return outcomes, len(used), len(full)


def compute_ap(rows, confidence_floor=0.05):
    ranked = []
    total_gt = 0
    for row in rows:
        outcomes, _, gt = greedy_outcomes(row, confidence_floor)
        ranked.extend(outcomes)
        total_gt += gt
    ranked.sort(key=lambda o: -o[0])
    tp = np.cumsum([o[1] for o in ranked])
    precision = tp / np.arange(1, len(tp) + 1)
    recall = tp / max(1, total_gt)
    return float(np.mean([precision[recall >= t].max() if np.any(recall >= t) else 0. for t in np.linspace(0, 1, 101)]))


def compute_mr2(rows, confidence_floor=0.05, fppi_points=None):
    """Standard log-average miss rate at 9 points log-spaced in [1e-2, 1e0] FPPI."""
    if fppi_points is None:
        fppi_points = np.logspace(-2, 0, 9)
    ranked = []
    total_gt = 0
    n_images = len(rows)
    for row in rows:
        outcomes, _, gt = greedy_outcomes(row, confidence_floor)
        ranked.extend(outcomes)
        total_gt += gt
    ranked.sort(key=lambda o: -o[0])
    tp = np.cumsum([o[1] for o in ranked])
    fp = np.cumsum([1 - o[1] for o in ranked])
    recall = tp / max(1, total_gt)
    fppi = fp / max(1, n_images)
    miss_rate = 1 - recall
    mrs = []
    for point in fppi_points:
        eligible = fppi <= point
        mrs.append(float(miss_rate[eligible][-1]) if np.any(eligible) else 1.0)
    mrs = np.clip(mrs, 1e-10, 1.0)
    return float(np.exp(np.mean(np.log(mrs)))), dict(fppi_points=fppi_points.tolist(), miss_rates=mrs.tolist())


def maximum_cardinality_matching(pred_boxes, gt_boxes, threshold=0.5):
    """Hopcroft-Karp-style augmenting-path maximum bipartite matching on the IoU>=threshold
    eligibility graph (reuses the same algorithm as summarize_detection_analysis.
    maximum_match_count, generalized to return the matched pairs, not just the count)."""
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return 0
    iou = overlaps(pred_boxes, gt_boxes)
    graph = {i: [j for j in range(len(gt_boxes)) if iou[i, j] >= threshold] for i in range(len(pred_boxes))}
    owners = {}

    def assign(p, seen):
        for g in graph[p]:
            if g in seen:
                continue
            seen.add(g)
            if g not in owners or assign(owners[g], seen):
                owners[g] = p
                return True
        return False

    return sum(assign(i, set()) for i in range(len(pred_boxes)))


def ji_at_threshold(rows, confidence):
    total_matched, total_fp, total_fn = 0, 0, 0
    for row in rows:
        predictions = clipped_predictions(row, confidence)
        full = row['full']
        if not predictions:
            total_fn += len(full)
            continue
        pred_boxes = [p[:4] for p in predictions]
        ignore = overlaps(pred_boxes, row['ignore'], True)
        non_ignored_idx = [i for i in range(len(predictions))
                            if not (ignore.shape[1] and ignore[i].max() > .5)]
        kept_boxes = [pred_boxes[i] for i in non_ignored_idx]
        matched = maximum_cardinality_matching(kept_boxes, full, threshold=0.5)
        total_matched += matched
        total_fp += len(kept_boxes) - matched
        total_fn += len(full) - matched
    denom = total_matched + total_fp + total_fn
    return dict(ji=total_matched / denom if denom else 0., matched=total_matched, fp=total_fp, fn=total_fn)


def compute_ji(rows, confidence_grid=None):
    """Best JI over a confidence-threshold sweep (the paper's 'JI score')."""
    if confidence_grid is None:
        confidence_grid = np.arange(0.05, 0.951, 0.05)
    trials = [dict(confidence=float(c), **ji_at_threshold(rows, float(c))) for c in confidence_grid]
    best = max(trials, key=lambda t: t['ji'])
    return best, trials


def evaluate_official(rows, name=''):
    ap = compute_ap(rows)
    mr2, mr_detail = compute_mr2(rows)
    best_ji, ji_trials = compute_ji(rows)
    result = dict(name=name, n_images=len(rows), ap=ap, mr2=mr2, mr_detail=mr_detail,
                  best_ji=best_ji, ji_trials=ji_trials)
    print(f'{name}: AP={ap:.4f} MR^-2={mr2:.4f} best_JI={best_ji["ji"]:.4f} (at conf={best_ji["confidence"]:.2f})', flush=True)
    return result
