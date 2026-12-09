"""Zero-shot RT-DETR (COCO-pretrained, never trained on MTMMC) on the same held-out validation
images used throughout D61/D66/D67/D68/D74 -- a quick, cheap check of whether a different,
officially-released detector architecture (transformer-based, not YOLO) behaves differently
on MTMMC's crowded factory scene out of the box. Official ultralytics-hosted weights only
(same trusted download path already used for yolo26n.pt in this project); no community/
third-party checkpoint is used here.

Reuses this project's own established detection evaluation convention (detection/evaluation.py's
greedy confidence-ordered IoU matching) and mtmmc_detector_eval.py's _Ref/load_yolo_labels
helpers, rather than inventing a new metric. Standalone: does not modify detection/detector.py,
which is hardcoded to ultralytics' YOLO class and not used here.

Exploratory, zero-shot only (no fine-tuning attempted). Not expected to beat the MTMMC-finetuned
YOLO checkpoints -- the question is only whether this architecture's out-of-the-box behavior on
crowded scenes differs interestingly from generic YOLO's.
"""

import argparse
import json
from pathlib import Path

from detection.evaluation import evaluate
from mtmmc_detector_eval import _Ref, load_yolo_labels

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--weights', default='rtdetr-l.pt', help='Official ultralytics RT-DETR weights name.')
    parser.add_argument('--confidences', type=float, nargs='+', default=[0.3, 0.5, 0.7])
    parser.add_argument('--image-size', type=int, default=1280)
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    parser.add_argument('--device', default='0')
    parser.add_argument('--max-images', type=int, default=None)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)

    from ultralytics import RTDETR
    model = RTDETR(args.weights)
    person_classes = [key for key, name in model.names.items() if name == 'person']
    if len(person_classes) != 1:
        raise ValueError('The selected model must have one class named person')
    person_class = person_classes[0]

    images = sorted((args.dataset / 'images' / args.split).glob('*.jpg'))
    if args.max_images:
        images = images[:args.max_images]
    print(f'{len(images)} validation images, RT-DETR weights={args.weights}', flush=True)

    from PIL import Image as PILImage

    summary = {}
    for confidence in args.confidences:
        total_matches = total_missed = total_unmatched = total_refs = total_dets = 0
        for image_path in images:
            label_path = args.dataset / 'labels' / args.split / f'{image_path.stem}.txt'
            result = model.predict(source=str(image_path), classes=[person_class], conf=confidence,
                                   imgsz=args.image_size, device=args.device, save=False, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            ordered = sorted(zip(boxes, scores), key=lambda item: (-item[1], tuple(item[0])))
            from detection.detector import Detection
            detections = [Detection(i, tuple(box), float(score)) for i, (box, score) in enumerate(ordered, start=1)]
            with PILImage.open(image_path) as im:
                width, height = im.size
            gt_boxes = load_yolo_labels(label_path, width, height)
            references = [_Ref(i, box) for i, box in enumerate(gt_boxes)]
            eval_result = evaluate(detections, references, threshold=args.iou_threshold, width=width, height=height)
            total_matches += len(eval_result.matches)
            total_missed += len(eval_result.missed_reference_ids)
            total_unmatched += len(eval_result.unmatched_detection_ids)
            total_refs += len(references)
            total_dets += len(detections)
        recall = total_matches / total_refs if total_refs else None
        precision = total_matches / total_dets if total_dets else None
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
        summary[str(confidence)] = dict(total_references=total_refs, total_detections=total_dets,
                                        matches=total_matches, missed=total_missed,
                                        unmatched_detections=total_unmatched, recall=recall,
                                        precision=precision, f1=f1,
                                        miss_rate=1 - recall if recall is not None else None)
        print(f'confidence={confidence}: recall={recall:.4f} precision={precision:.4f} f1={f1:.4f} '
             f'({total_missed}/{total_refs} missed)', flush=True)

    metadata = dict(schema_version=1, note=__doc__.strip(), weights=args.weights, dataset=str(args.dataset),
                    split=args.split, images=len(images), image_size=args.image_size,
                    iou_threshold=args.iou_threshold, summary=summary)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
