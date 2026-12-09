"""Build a YOLO-format person-detection fine-tuning dataset from MTMMC's own ground truth
(scene s01, all 16 cameras), to close the gap a prior measurement found: a generic,
never-fine-tuned YOLO detector misses 58.4% of real people in this factory environment --
the single largest measured bottleneck in this project's real (non-GT-oracle) pipeline so far
(docs/research_log.md D54).

Split strategy: TEMPORAL, not random-frame or random-identity. Adjacent video frames are
near-duplicates (23 fps, same people barely moving frame to frame); a random frame split would
leak validation information into training through near-identical neighboring frames, exactly the
kind of leakage already found and fixed once this session for the identity-matching evaluations
(D58). Train = the first `--train-fraction` of each camera's own frame range; validation = the
remaining later frames, a single clean temporal cut per camera, never interleaved.

Images are extracted from the tar once (cached under --work-dir, reused across runs). Labels are
built directly from gt.txt boxes, filtered the same way every other MTMMC script in this project
filters boxes (drop rows with no positive-area intersection with the 1920x1080 frame; clip to image
bounds), converted to YOLO format (class 0 'person', normalized cx,cy,w,h).

Development-set dataset-construction script. No model training here (see
mtmmc_yolo_finetune.py).
"""

import argparse
import json
from pathlib import Path
import random
import tarfile

from PIL import Image

ROOT = Path(__file__).resolve().parent


def parse_gt_for_split(tar_path: Path, scene: str, cameras: list[int],
                       image_size: tuple[int, int] = (1920, 1080)) -> dict[tuple[int, int], list]:
    """{(camera, frame): [(x1,y1,x2,y2), ...]} -- every person box in every frame, clipped and
    visibility-filtered, no identity label kept (detection fine-tuning does not need identity)."""
    width_px, height_px = image_size
    rows: dict[tuple[int, int], list] = {}
    dropped = 0
    targets = {f'{scene}/c{cam:02d}/gt/gt.txt': cam for cam in cameras}
    with tarfile.open(tar_path, mode='r') as tar:
        for member in tar:
            if member.name not in targets:
                continue
            camera = targets[member.name]
            content = tar.extractfile(member).read().decode('utf-8', errors='replace')
            for line in content.splitlines():
                parts = line.split(',')
                if len(parts) < 6:
                    continue
                frame = int(parts[0])
                left, top, width, height = (float(v) for v in parts[2:6])
                x1, y1, x2, y2 = left, top, left + width, top + height
                if not (max(0, x1) < min(width_px, x2) and max(0, y1) < min(height_px, y2)):
                    dropped += 1
                    continue
                x1c, y1c = max(0., x1), max(0., y1)
                x2c, y2c = min(float(width_px), x2), min(float(height_px), y2)
                rows.setdefault((camera, frame), []).append((x1c, y1c, x2c, y2c))
    if dropped:
        print(f'parse_gt_for_split: dropped {dropped} rows with no visible-area intersection', flush=True)
    return rows


def to_yolo_label(boxes: list[tuple[float, float, float, float]], width: int, height: int) -> str:
    lines = []
    for x1, y1, x2, y2 in boxes:
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        w, h = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tar', type=Path, required=True)
    parser.add_argument('--scene', default='s01')
    parser.add_argument('--cameras', type=int, nargs='+', default=list(range(1, 17)))
    parser.add_argument('--frame-end', type=int, default=7362)
    parser.add_argument('--train-fraction', type=float, default=.8,
                        help='Temporal cut per camera: [0, cut) is train, [cut, frame_end) is val.')
    parser.add_argument('--train-stride', type=int, default=5,
                        help='Sample every Nth frame for TRAIN images (reduce near-duplicate '
                             'redundancy and dataset size); default 5 (~4.6 fps at 23 fps native).')
    parser.add_argument('--val-stride', type=int, default=23,
                        help='Sample every Nth frame for VAL images; default 23 (~1 fps), matching '
                             'this project\'s own established MTMMC evaluation rate elsewhere.')
    parser.add_argument('--min-frame', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True, help='YOLO dataset root to create.')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new, empty output directory to preserve previous datasets')
    args.output.mkdir(parents=True, exist_ok=True)

    rows = parse_gt_for_split(args.tar, args.scene, args.cameras)
    cut = args.min_frame + round((args.frame_end - args.min_frame) * args.train_fraction)
    print(f'Temporal cut at frame {cut} (train [{args.min_frame},{cut}), val [{cut},{args.frame_end}))', flush=True)

    splits: dict[str, set[tuple[int, int]]] = {'train': set(), 'val': set()}
    for camera in args.cameras:
        train_frames = range(args.min_frame, cut, args.train_stride)
        val_frames = range(cut, args.frame_end, args.val_stride)
        splits['train'].update((camera, f) for f in train_frames)
        splits['val'].update((camera, f) for f in val_frames)

    for split in ('train', 'val'):
        (args.output / 'images' / split).mkdir(parents=True, exist_ok=True)
        (args.output / 'labels' / split).mkdir(parents=True, exist_ok=True)

    needed = splits['train'] | splits['val']
    targets = {f'{args.scene}/c{cam:02d}/rgb/{frame:06d}.jpg': (cam, frame) for cam, frame in needed}
    extracted, with_person, empty = 0, 0, 0
    with tarfile.open(args.tar, mode='r') as tar:
        for member in tar:
            if member.name not in targets:
                continue
            camera, frame = targets[member.name]
            split = 'train' if (camera, frame) in splits['train'] else 'val'
            stem = f'C{camera:02d}_{frame:06d}'
            with tar.extractfile(member) as source:
                with Image.open(source) as image:
                    image = image.convert('RGB')
                    image.save(args.output / 'images' / split / f'{stem}.jpg', quality=95)
            boxes = rows.get((camera, frame), [])
            label_text = to_yolo_label(boxes, image.width, image.height)
            (args.output / 'labels' / split / f'{stem}.txt').write_text(label_text)
            extracted += 1
            with_person += bool(boxes)
            empty += not boxes
    print(f'Extracted {extracted} images ({with_person} with >=1 person, {empty} empty -- kept as '
         f'hard negatives, standard YOLO practice, not dropped)', flush=True)
    for split in ('train', 'val'):
        count = len(list((args.output / 'images' / split).glob('*.jpg')))
        print(f'{split}: {count} images', flush=True)

    yaml_text = (f"path: {args.output.resolve()}\ntrain: images/train\nval: images/val\n"
                "names:\n  0: person\n")
    (args.output / 'dataset.yaml').write_text(yaml_text)
    manifest = dict(schema_version=1, note=__doc__.strip(), scene=args.scene, cameras=args.cameras,
                   frame_end=args.frame_end, train_fraction=args.train_fraction, temporal_cut=cut,
                   train_stride=args.train_stride, val_stride=args.val_stride,
                   train_images=len(list((args.output / 'images' / 'train').glob('*.jpg'))),
                   val_images=len(list((args.output / 'images' / 'val').glob('*.jpg'))))
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
