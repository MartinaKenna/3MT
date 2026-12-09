"""Test whether DIoU-NMS helps or hurts single-image detection recall on MTMMC's factory scene.

DIoU-NMS (crowd_detection/nms_sweep.py's diou_nms) is validated in this project as a real,
replicated recall gain for CrowdHuman-style crowded-pedestrian detection (docs/research_log.md
E14-E22), but was found to significantly HURT recall when transferred to WILDTRACK (E23),
concentrated exactly on the crowded subset it was meant to help. E23's explicit decision was
"do not deploy DIoU-NMS in the WILDTRACK-facing parts of this project (detector.py,
run_detection_analysis.py) based on the CrowdHuman result" -- MTMMC is a third domain where this
has never been tested, and the CrowdHuman->WILDTRACK negative transfer is evidence AGAINST
assuming it transfers here either. This script never touches detection/detector.py or the real
agent pipeline: it is a standalone, single-image evaluation only, following E23's own precedent.

Both NMS variants are applied to the SAME near-raw candidate pool per image (ultralytics
iou=0.999, a low confidence floor, high max_det -- E23's own documented proxy for "minimal
internal suppression", since ultralytics' high-level predict() API does not expose literal
pre-NMS tensors), so any difference is attributable to the suppression rule alone, not to
different underlying candidate sets. Reuses detection/evaluation.py's evaluate() (same
convention as D61/mtmmc_detector_eval.py) and crowd_detection/nms_sweep.py's diou_nms()/
box_iou_np() (the exact validated implementation, not a reimplementation).

Single confidence operating point, single run -- a quick probe, not the bootstrap-powered rigor
of E23. Development-set result, not a paper-ready claim.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from crowd_detection.nms_sweep import box_iou_np, diou_nms
from detection.detector import Detection, DetectorConfig, PersonDetector
from detection.evaluation import evaluate
from mtmmc_detector_eval import _Ref, load_yolo_labels

ROOT = Path(__file__).resolve().parent


def greedy_nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float, max_det: int = 300):
    order = np.argsort(-scores)
    boxes, scores = boxes[order], scores[order]
    ious = box_iou_np(boxes, boxes)
    suppressed = np.zeros(len(boxes), dtype=bool)
    keep = []
    for i in range(len(boxes)):
        if suppressed[i]:
            continue
        keep.append(i)
        if len(keep) >= max_det:
            break
        suppressed |= ious[i] > iou_thres
        suppressed[i] = False
    return boxes[keep], scores[keep]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/yolo26n.pt')
    parser.add_argument('--confidence', type=float, default=0.1, help='Final confidence floor, applied after NMS.')
    parser.add_argument('--raw-confidence', type=float, default=0.05, help='Candidate-pool floor before NMS (E23 convention).')
    parser.add_argument('--image-size', type=int, default=1280)
    parser.add_argument('--iou-threshold', type=float, default=0.5, help='Evaluation IoU-match threshold.')
    parser.add_argument('--baseline-nms-iou', type=float, default=0.7)
    parser.add_argument('--diou-iou-thres', type=float, default=0.6, help='E14/E23 validated setting.')
    parser.add_argument('--diou-beta', type=float, default=1.0, help='E14/E23 validated setting.')
    parser.add_argument('--device', default='0')
    parser.add_argument('--max-images', type=int, default=None)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.confidence < args.raw_confidence:
        parser.error('--confidence must be >= --raw-confidence (the candidate-pool floor)')

    images = sorted((args.dataset / 'images' / args.split).glob('*.jpg'))
    if args.max_images:
        images = images[:args.max_images]
    print(f'{len(images)} validation images', flush=True)

    detector_config = DetectorConfig(model=str(args.checkpoint), confidence=args.raw_confidence,
                                     image_size=args.image_size, device=args.device)
    detector = PersonDetector(detector_config, ROOT)

    variants = {'baseline_nms': lambda b, s: greedy_nms(b, s, args.baseline_nms_iou),
               'diou_nms': lambda b, s: diou_nms(b, s, args.diou_iou_thres, args.diou_beta)}
    totals = {name: dict(matches=0, missed=0, unmatched=0, refs=0, dets=0) for name in variants}
    per_image = {name: [] for name in variants}

    for image_path in images:
        label_path = args.dataset / 'labels' / args.split / f'{image_path.stem}.txt'
        raw_result = detector.model.predict(source=str(image_path), classes=[detector.person_class],
                                            conf=args.raw_confidence, imgsz=args.image_size,
                                            device=args.device, iou=0.999, max_det=1000,
                                            save=False, verbose=False)[0]
        raw_boxes = raw_result.boxes.xyxy.cpu().numpy()
        raw_scores = raw_result.boxes.conf.cpu().numpy()
        with Image.open(image_path) as im:
            width, height = im.size
        gt_boxes = load_yolo_labels(label_path, width, height)
        references = [_Ref(i, box) for i, box in enumerate(gt_boxes)]

        for name, apply_nms in variants.items():
            if len(raw_boxes):
                boxes, scores = apply_nms(raw_boxes, raw_scores)
            else:
                boxes, scores = raw_boxes, raw_scores
            keep = scores >= args.confidence
            boxes, scores = boxes[keep], scores[keep]
            ordered = sorted(zip(boxes.tolist(), scores.tolist()), key=lambda item: (-item[1], tuple(item[0])))
            detections = [Detection(i, tuple(box), float(score)) for i, (box, score) in enumerate(ordered, start=1)]
            result = evaluate(detections, references, threshold=args.iou_threshold, width=width, height=height)
            t = totals[name]
            t['matches'] += len(result.matches); t['missed'] += len(result.missed_reference_ids)
            t['unmatched'] += len(result.unmatched_detection_ids); t['refs'] += len(references); t['dets'] += len(detections)
            per_image[name].append(dict(image=image_path.name, matches=len(result.matches),
                                        missed=len(result.missed_reference_ids),
                                        unmatched=len(result.unmatched_detection_ids), references=len(references)))

    summary = {}
    for name, t in totals.items():
        recall = t['matches'] / t['refs'] if t['refs'] else None
        precision = t['matches'] / t['dets'] if t['dets'] else None
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
        summary[name] = dict(total_references=t['refs'], total_detections=t['dets'], matches=t['matches'],
                            missed=t['missed'], unmatched_detections=t['unmatched'],
                            recall=recall, precision=precision, f1=f1)
        print(f'{name}: recall={recall:.4f} precision={precision:.4f} f1={f1:.4f} '
             f'({t["missed"]}/{t["refs"]} missed)', flush=True)
        (args.output / f'{name}_per_image.json').write_text(json.dumps(per_image[name], indent=2))

    metadata = dict(schema_version=1, note=__doc__.strip(), dataset=str(args.dataset), split=args.split,
                    checkpoint=str(args.checkpoint), images=len(images), confidence=args.confidence,
                    raw_confidence=args.raw_confidence, image_size=args.image_size,
                    iou_threshold=args.iou_threshold, baseline_nms_iou=args.baseline_nms_iou,
                    diou_iou_thres=args.diou_iou_thres, diou_beta=args.diou_beta, summary=summary)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
