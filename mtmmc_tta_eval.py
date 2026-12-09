"""Test-time augmentation (TTA, ultralytics' own multi-scale+flip `augment=True`) on MTMMC --
a cheap, training-free lever the literature review (`research_notes/MTMMC detector tracker
SOTA/training_free_recall_boosts.md`) flagged as the best-evidenced general-purpose recall
booster (COCO: +1.2 mAP/+1.5 mAR at ~1.8-3x inference cost), though with no crowd-pedestrian-
specific evidence located -- this is this project's own direct measurement of whether that
COCO-level gain transfers to MTMMC's crowded factory scene.

Standalone script, like mtmmc_diou_nms_eval.py: never touches detection/detector.py (which has
no `augment` parameter), calls `model.predict(..., augment=...)` directly. Reuses this project's
established detection-evaluation convention (detection/evaluation.py, mtmmc_detector_eval.py's
`_Ref`/`load_yolo_labels`) so results are directly comparable to D61/D66/D67.

Single confidence operating point per checkpoint (D61's own matched-recall choices), single run,
no bootstrap. Development-set result.
"""

import argparse
import json
from pathlib import Path
import time

from PIL import Image

from detection.detector import Detection, DetectorConfig, PersonDetector
from detection.evaluation import evaluate
from mtmmc_detector_eval import _Ref, load_yolo_labels

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/yolo26n.pt')
    parser.add_argument('--confidence', type=float, default=0.1)
    parser.add_argument('--image-size', type=int, default=1280)
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    parser.add_argument('--device', default='0')
    parser.add_argument('--max-images', type=int, default=None)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)

    images = sorted((args.dataset / 'images' / args.split).glob('*.jpg'))
    if args.max_images:
        images = images[:args.max_images]
    print(f'{len(images)} validation images', flush=True)

    detector_config = DetectorConfig(model=str(args.checkpoint), confidence=args.confidence,
                                     image_size=args.image_size, device=args.device)
    detector = PersonDetector(detector_config, ROOT)

    variants = {'baseline': False, 'tta': True}
    totals = {name: dict(matches=0, missed=0, unmatched=0, refs=0, dets=0, seconds=0.) for name in variants}
    per_image = {name: [] for name in variants}

    for image_path in images:
        label_path = args.dataset / 'labels' / args.split / f'{image_path.stem}.txt'
        with Image.open(image_path) as im:
            width, height = im.size
        gt_boxes = load_yolo_labels(label_path, width, height)
        references = [_Ref(i, box) for i, box in enumerate(gt_boxes)]

        for name, augment in variants.items():
            t0 = time.perf_counter()
            result_obj = detector.model.predict(source=str(image_path), classes=[detector.person_class],
                                                conf=args.confidence, imgsz=args.image_size,
                                                device=args.device, augment=augment,
                                                save=False, verbose=False)[0]
            totals[name]['seconds'] += time.perf_counter() - t0
            boxes = result_obj.boxes.xyxy.cpu().tolist()
            scores = result_obj.boxes.conf.cpu().tolist()
            ordered = sorted(zip(boxes, scores), key=lambda item: (-item[1], tuple(item[0])))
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
                            recall=recall, precision=precision, f1=f1,
                            seconds_per_image=t['seconds'] / len(images) if images else None)
        print(f'{name}: recall={recall:.4f} precision={precision:.4f} f1={f1:.4f} '
             f'({t["missed"]}/{t["refs"]} missed), {t["seconds"]/len(images)*1000:.1f} ms/image', flush=True)
        (args.output / f'{name}_per_image.json').write_text(json.dumps(per_image[name], indent=2))

    metadata = dict(schema_version=1, note=__doc__.strip(), dataset=str(args.dataset), split=args.split,
                    checkpoint=str(args.checkpoint), images=len(images), confidence=args.confidence,
                    image_size=args.image_size, iou_threshold=args.iou_threshold, summary=summary)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
