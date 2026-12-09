"""Fine-tune the project's YOLO person detector on MTMMC's own ground truth (scene s01), to
close the single largest measured bottleneck in the real (non-GT-oracle) pipeline so far: a
58.4% miss rate from the generic, never-fine-tuned detector in this factory environment
(docs/research_log.md D54).

Recipe informed by a literature check (not a single fixed recipe exists for this exact data
scale -- gaps flagged explicitly): AdamW, low learning rate (lr0=0.001) to preserve pretrained
COCO features while adapting to the new domain; `--freeze` exposed as a sweepable parameter
since the literature gives conflicting defaults for small-dataset vs. far-domain fine-tuning
(this project is arguably both) rather than one being assumed correct. Training data from
mtmmc_yolo_dataset_prep.py's temporal (not random-frame) train/val split, which avoids
near-duplicate-frame leakage between the two splits.

Preserves the agent architecture: this only produces a new detector checkpoint file, loadable
by detection/detector.py's PersonDetector exactly like the stock pretrained one. Development-set
result, not a paper-ready claim.
"""

import argparse
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-yaml', type=Path, required=True)
    parser.add_argument('--base-weights', type=Path, default=ROOT / 'weights/yolo26n.pt')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=15, help='Early-stopping patience.')
    parser.add_argument('--imgsz', type=int, default=1280, help='Matches this project\'s DetectorConfig default.')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--lr0', type=float, default=0.001)
    parser.add_argument('--freeze', type=int, default=None,
                        help='Freeze the first N layers (backbone-heavy fine-tuning). Omit for full fine-tuning.')
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='Use only this fraction of the training set (ultralytics own subsetting), '
                             'for a faster development-scale run under real time constraints.')
    parser.add_argument('--device', default='0')
    parser.add_argument('--project', type=Path, default=ROOT / 'results/yolo_finetune')
    parser.add_argument('--name', required=True, help='Run name, e.g. full_finetune or freeze10.')
    args = parser.parse_args()
    started = time.perf_counter()

    from ultralytics import YOLO
    model = YOLO(str(args.base_weights))
    train_kwargs = dict(data=str(args.dataset_yaml), epochs=args.epochs, patience=args.patience,
                        imgsz=args.imgsz, batch=args.batch, lr0=args.lr0, optimizer='AdamW',
                        device=args.device, project=str(args.project), name=args.name,
                        exist_ok=False, verbose=True, plots=True, fraction=args.fraction)
    if args.freeze is not None:
        train_kwargs['freeze'] = args.freeze
    results = model.train(**train_kwargs)

    run_dir = Path(results.save_dir)
    best_weights = run_dir / 'weights' / 'best.pt'
    metadata = dict(schema_version=1, note=__doc__.strip(), base_weights=str(args.base_weights),
                    dataset_yaml=str(args.dataset_yaml), epochs=args.epochs, patience=args.patience,
                    imgsz=args.imgsz, batch=args.batch, lr0=args.lr0, freeze=args.freeze,
                    run_dir=str(run_dir), best_weights=str(best_weights),
                    final_metrics={k: float(v) for k, v in results.results_dict.items()},
                    elapsed_seconds=time.perf_counter() - started)
    (run_dir / 'finetune_metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    main()
