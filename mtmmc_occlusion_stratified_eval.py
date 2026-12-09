"""Stratify single-image detection recall by an occlusion/crowding proxy on MTMMC.

MTMMC's own `gt.txt` has no visibility/occlusion column (confirmed by direct inspection: exactly
6 fields per row -- frame, person_id, left, top, width, height -- unlike MOTChallenge's 9-field
convention with its own visibility ratio). So "occlusion level" here is a proxy, not a ground-
truth label: each GT box's crowding score is the MAX IoU it has with any OTHER GT box in the
same image (0.0 for a person alone in frame, higher as another person's box overlaps it more).
This is the same proxy classically used when per-box visibility annotations are not available
(e.g. CrowdHuman-adjacent crowd-detection literature), not an invented metric for this project.

Reuses this project's own established detection-evaluation convention (detection/evaluation.py's
greedy confidence-ordered IoU matching, same as mtmmc_detector_eval.py/D61) and its `_Ref`/
`load_yolo_labels` helpers -- only the post-hoc stratification by crowding bin is new.

Answers: is the existing detector's (58.4% miss rate, D54) recall gap concentrated on crowded/
occluded people specifically, or roughly uniform regardless of crowding? And does fine-tuning
(D61) close the gap more on crowded boxes specifically, or uniformly?

Measurement-only, single run, no training. Development-set result.
"""

import argparse
import json
from pathlib import Path

from PIL import Image

from detection.detector import DetectorConfig, PersonDetector
from detection.evaluation import evaluate
from mtmmc_detector_eval import _Ref, load_yolo_labels

ROOT = Path(__file__).resolve().parent

BIN_EDGES = (0.0, 0.1, 0.3, 0.5, 0.7, 1.0001)
BIN_LABELS = ('0.0 (alone)', '0.0-0.1', '0.1-0.3', '0.3-0.5', '0.5-0.7', '0.7-1.0')


def crowding_scores(boxes: list[tuple[float, float, float, float]]) -> list[float]:
    from detection.evaluation import intersection_over_union
    scores = []
    for i, box in enumerate(boxes):
        best = 0.0
        for j, other in enumerate(boxes):
            if i == j:
                continue
            iou = intersection_over_union(box, other)
            if iou > best:
                best = iou
        scores.append(best)
    return scores


def bin_index(score: float) -> int:
    for i in range(len(BIN_EDGES) - 1):
        if BIN_EDGES[i] <= score < BIN_EDGES[i + 1]:
            return i
    return len(BIN_EDGES) - 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--names', nargs='+', required=True)
    parser.add_argument('--confidences', type=float, nargs='+', required=True,
                        help='One confidence threshold per checkpoint, same order (thresholds are '
                             'not comparable across differently-trained checkpoints, D61).')
    parser.add_argument('--image-size', type=int, default=1280)
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    parser.add_argument('--device', default='0')
    parser.add_argument('--max-images', type=int, default=None)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(args.checkpoints) != len(args.names) or len(args.checkpoints) != len(args.confidences):
        parser.error('--checkpoints, --names and --confidences must have the same length')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)

    images = sorted((args.dataset / 'images' / args.split).glob('*.jpg'))
    if args.max_images:
        images = images[:args.max_images]
    print(f'{len(images)} validation images', flush=True)

    # Crowding score depends only on GT boxes, computed once and shared across checkpoints.
    gt_boxes_by_image: dict[str, list] = {}
    gt_crowding_by_image: dict[str, list] = {}
    for image_path in images:
        label_path = args.dataset / 'labels' / args.split / f'{image_path.stem}.txt'
        with Image.open(image_path) as im:
            width, height = im.size
        boxes = load_yolo_labels(label_path, width, height)
        gt_boxes_by_image[image_path.name] = boxes
        gt_crowding_by_image[image_path.name] = crowding_scores(boxes)
    total_gt = sum(len(v) for v in gt_boxes_by_image.values())
    bin_counts = [0] * len(BIN_LABELS)
    for scores in gt_crowding_by_image.values():
        for s in scores:
            bin_counts[bin_index(s)] += 1
    print(f'{total_gt} total GT boxes, crowding-bin population: '
         f'{dict(zip(BIN_LABELS, bin_counts))}', flush=True)

    summary = {}
    for checkpoint, name, confidence in zip(args.checkpoints, args.names, args.confidences):
        detector_config = DetectorConfig(model=str(checkpoint), confidence=confidence,
                                         image_size=args.image_size, device=args.device)
        detector = PersonDetector(detector_config, ROOT)
        matched_per_bin = [0] * len(BIN_LABELS)
        total_per_bin = list(bin_counts)
        total_matches = total_refs = total_dets = 0
        for image_path in images:
            boxes = gt_boxes_by_image[image_path.name]
            scores = gt_crowding_by_image[image_path.name]
            references = [_Ref(i, box) for i, box in enumerate(boxes)]
            detections, _ = detector.detect(image_path)
            with Image.open(image_path) as im:
                width, height = im.size
            result = evaluate(detections, references, threshold=args.iou_threshold, width=width, height=height)
            missed = set(result.missed_reference_ids)
            for i in range(len(boxes)):
                if i not in missed:
                    matched_per_bin[bin_index(scores[i])] += 1
            total_matches += len(result.matches)
            total_refs += len(references)
            total_dets += len(detections)
        recall_per_bin = {label: (matched_per_bin[i] / total_per_bin[i] if total_per_bin[i] else None)
                          for i, label in enumerate(BIN_LABELS)}
        overall_recall = total_matches / total_refs if total_refs else None
        summary[name] = dict(checkpoint=str(checkpoint), confidence=confidence,
                             overall_recall=overall_recall, overall_miss_rate=1 - overall_recall if overall_recall is not None else None,
                             total_references=total_refs, total_detections=total_dets, total_matches=total_matches,
                             bin_population=dict(zip(BIN_LABELS, total_per_bin)),
                             bin_matched=dict(zip(BIN_LABELS, matched_per_bin)),
                             recall_per_bin=recall_per_bin)
        print(f'{name}: overall recall={overall_recall:.4f}', flush=True)
        for label in BIN_LABELS:
            r = recall_per_bin[label]
            print(f'  crowding {label}: recall={r:.4f} ({matched_per_bin[BIN_LABELS.index(label)]}/'
                 f'{total_per_bin[BIN_LABELS.index(label)]})' if r is not None else f'  crowding {label}: no GT boxes',
                 flush=True)

    metadata = dict(schema_version=1, note=__doc__.strip(), dataset=str(args.dataset), split=args.split,
                    images=len(images), image_size=args.image_size, iou_threshold=args.iou_threshold,
                    bin_edges=BIN_EDGES, bin_labels=BIN_LABELS, total_gt_boxes=total_gt,
                    bin_population_overall=dict(zip(BIN_LABELS, bin_counts)), summary=summary)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
