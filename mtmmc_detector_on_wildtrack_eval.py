"""Generalization check: does the MTMMC-finetuned detector (trained only on scene s01's factory
footage) still find people in WILDTRACK (EPFL campus square, completely different people, place,
cameras, never seen in training)? This is a genuinely identity-independent test, unlike restricting
MTMMC's own evaluation window to frames never used in training (D82) -- the same real individuals
very plausibly reappear throughout MTMMC's own single ~5.5-minute scenario, so a temporal
train/held-out split within it does not guarantee unseen identities the way a wholly different
dataset does.

Reuses this project's own established detection evaluation convention (detection/evaluation.py's
greedy confidence-ordered IoU matching), applied to WILDTRACK's own annotation format (one JSON
file per frame, each entry a person with per-camera-view pixel boxes, -1 sentinel for views where
that person is not visible) instead of MTMMC's YOLO-label format. Standalone script; does not
modify detection/detector.py or detection/evaluation.py.

Zero-shot: the detector is not fine-tuned on WILDTRACK at all. Run entirely locally (this
project's own .venv has ultralytics + CUDA available), no cluster job needed.
"""

import argparse
import json
from pathlib import Path

from detection.detector import DetectorConfig, PersonDetector
from detection.evaluation import evaluate

ROOT = Path(__file__).resolve().parent


class _Ref:
    __slots__ = ('person_id', 'bbox')

    def __init__(self, person_id: int, bbox: tuple[float, float, float, float]):
        self.person_id, self.bbox = person_id, bbox

    def intersects_image(self, width: int, height: int) -> bool:
        x1, y1, x2, y2 = self.bbox
        return max(0, x1) < min(width, x2) and max(0, y1) < min(height, y2)


def load_wildtrack_refs(annotation_path: Path, view_num: int) -> list[_Ref]:
    entries = json.loads(annotation_path.read_text())
    refs = []
    for entry in entries:
        for view in entry['views']:
            if view['viewNum'] != view_num:
                continue
            if view['xmin'] == -1:
                continue
            refs.append(_Ref(entry['personID'], (view['xmin'], view['ymin'], view['xmax'], view['ymax'])))
    return refs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wildtrack-root', type=Path, default=ROOT / 'data/wildtrack_full_c1c2')
    parser.add_argument('--cameras', nargs='+', default=['C1', 'C2'])
    parser.add_argument('--view-nums', type=int, nargs='+', default=[0, 1], help='WILDTRACK viewNum per camera, same order as --cameras.')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/mtmmc_fullbudget_best.pt')
    parser.add_argument('--confidence', type=float, default=0.4)
    parser.add_argument('--image-size', type=int, default=1280)
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    parser.add_argument('--device', default='0')
    parser.add_argument('--max-frames', type=int, default=None)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(args.cameras) != len(args.view_nums):
        parser.error('--cameras and --view-nums must have the same length')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)

    detector_config = DetectorConfig(model=str(args.checkpoint), confidence=args.confidence,
                                     image_size=args.image_size, device=args.device)
    detector = PersonDetector(detector_config, ROOT)

    annotation_dir = args.wildtrack_root / 'annotations'
    annotation_files = sorted(annotation_dir.glob('*.json'))
    if args.max_frames:
        annotation_files = annotation_files[:args.max_frames]
    print(f'{len(annotation_files)} annotated frames, cameras {args.cameras}', flush=True)

    from PIL import Image as PILImage

    total_matches = total_missed = total_unmatched = total_refs = total_dets = 0
    per_camera = {cam: dict(matches=0, missed=0, unmatched=0, refs=0) for cam in args.cameras}
    for ann_path in annotation_files:
        for camera, view_num in zip(args.cameras, args.view_nums):
            image_path = args.wildtrack_root / 'images' / camera / f'{ann_path.stem}.png'
            if not image_path.exists():
                continue
            references = load_wildtrack_refs(ann_path, view_num)
            detections, _ = detector.detect(image_path)
            with PILImage.open(image_path) as im:
                width, height = im.size
            result = evaluate(detections, references, threshold=args.iou_threshold, width=width, height=height)
            total_matches += len(result.matches)
            total_missed += len(result.missed_reference_ids)
            total_unmatched += len(result.unmatched_detection_ids)
            total_refs += len(references)
            total_dets += len(detections)
            per_camera[camera]['matches'] += len(result.matches)
            per_camera[camera]['missed'] += len(result.missed_reference_ids)
            per_camera[camera]['unmatched'] += len(result.unmatched_detection_ids)
            per_camera[camera]['refs'] += len(references)

    recall = total_matches / total_refs if total_refs else None
    precision = total_matches / total_dets if total_dets else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
    print(f'OVERALL: recall={recall:.4f} precision={precision:.4f} f1={f1:.4f} '
         f'({total_missed}/{total_refs} missed)', flush=True)
    for camera, stats in per_camera.items():
        r = stats['matches'] / stats['refs'] if stats['refs'] else None
        p = stats['matches'] / (stats['matches'] + stats['unmatched']) if (stats['matches'] + stats['unmatched']) else None
        print(f'  {camera}: recall={r} precision={p} refs={stats["refs"]}', flush=True)

    metadata = dict(schema_version=1, note=__doc__.strip(), checkpoint=str(args.checkpoint),
                    wildtrack_root=str(args.wildtrack_root), cameras=args.cameras,
                    frames=len(annotation_files), confidence=args.confidence, image_size=args.image_size,
                    iou_threshold=args.iou_threshold,
                    overall=dict(total_references=total_refs, total_detections=total_dets,
                                matches=total_matches, missed=total_missed, unmatched_detections=total_unmatched,
                                recall=recall, precision=precision, f1=f1),
                    per_camera=per_camera)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
