"""Compare detector checkpoints (e.g. generic pretrained vs. MTMMC-finetuned) on the SAME
held-out validation images from mtmmc_yolo_dataset_prep.py's temporal split -- the images the
fine-tuned detector never trained on, same images used for both checkpoints, so any difference
is attributable to the checkpoint alone.

Reuses this project's own established detection evaluation convention
(detection/evaluation.py's greedy confidence-ordered IoU matching) rather than inventing a new
one, so results are directly comparable in method to any earlier single-image geometric
evaluation elsewhere in this project.
"""

import argparse
import json
from pathlib import Path

from detection.detector import DetectorConfig, PersonDetector
from detection.evaluation import evaluate

ROOT = Path(__file__).resolve().parent


def load_yolo_labels(path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
    if not path.exists() or not path.read_text().strip():
        return []
    boxes = []
    for line in path.read_text().strip().splitlines():
        _, cx, cy, w, h = (float(v) for v in line.split())
        x1 = (cx - w / 2) * width
        y1 = (cy - h / 2) * height
        x2 = (cx + w / 2) * width
        y2 = (cy + h / 2) * height
        boxes.append((x1, y1, x2, y2))
    return boxes


class _Ref:
    __slots__ = ('person_id', 'bbox')

    def __init__(self, person_id: int, bbox: tuple[float, float, float, float]):
        self.person_id, self.bbox = person_id, bbox

    def intersects_image(self, width: int, height: int) -> bool:
        x1, y1, x2, y2 = self.bbox
        return max(0, x1) < min(width, x2) and max(0, y1) < min(height, y2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True, help='YOLO dataset root from mtmmc_yolo_dataset_prep.py.')
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True,
                        help='One or more detector .pt files to compare, e.g. generic + fine-tuned.')
    parser.add_argument('--names', nargs='+', required=True, help='Label for each checkpoint, same order.')
    parser.add_argument('--confidence', type=float, default=0.1)
    parser.add_argument('--image-size', type=int, default=1280)
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    parser.add_argument('--device', default='0')
    parser.add_argument('--max-images', type=int, default=None, help='Cap for a quick smoke run.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(args.checkpoints) != len(args.names):
        parser.error('--checkpoints and --names must have the same length')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)

    images = sorted((args.dataset / 'images' / args.split).glob('*.jpg'))
    if args.max_images:
        images = images[:args.max_images]
    print(f'{len(images)} validation images', flush=True)

    summary = {}
    for checkpoint, name in zip(args.checkpoints, args.names):
        detector_config = DetectorConfig(model=str(checkpoint), confidence=args.confidence,
                                         image_size=args.image_size, device=args.device)
        detector = PersonDetector(detector_config, ROOT)
        total_matches = total_missed = total_unmatched = total_refs = total_dets = 0
        per_image = []
        for image_path in images:
            label_path = args.dataset / 'labels' / args.split / f'{image_path.stem}.txt'
            detections, _ = detector.detect(image_path)
            from PIL import Image
            with Image.open(image_path) as im:
                width, height = im.size
            boxes = load_yolo_labels(label_path, width, height)
            references = [_Ref(i, box) for i, box in enumerate(boxes)]
            result = evaluate(detections, references, threshold=args.iou_threshold, width=width, height=height)
            total_matches += len(result.matches)
            total_missed += len(result.missed_reference_ids)
            total_unmatched += len(result.unmatched_detection_ids)
            total_refs += len(references)
            total_dets += len(detections)
            per_image.append(dict(image=image_path.name, matches=len(result.matches),
                                  missed=len(result.missed_reference_ids),
                                  unmatched=len(result.unmatched_detection_ids), references=len(references)))
        recall = total_matches / total_refs if total_refs else None
        precision = total_matches / total_dets if total_dets else None
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
        summary[name] = dict(checkpoint=str(checkpoint), total_references=total_refs,
                            total_detections=total_dets, matches=total_matches, missed=total_missed,
                            unmatched_detections=total_unmatched, recall=recall, precision=precision, f1=f1,
                            miss_rate=1 - recall if recall is not None else None)
        print(f'{name}: recall={recall:.4f} precision={precision:.4f} f1={f1:.4f} '
             f'miss_rate={1-recall:.4f} ({total_missed}/{total_refs} missed)', flush=True)
        (args.output / f'{name}_per_image.json').write_text(json.dumps(per_image, indent=2))

    metadata = dict(schema_version=1, note=__doc__.strip(), dataset=str(args.dataset), split=args.split,
                    images=len(images), confidence=args.confidence, image_size=args.image_size,
                    iou_threshold=args.iou_threshold, summary=summary)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
