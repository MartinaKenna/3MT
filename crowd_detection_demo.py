"""Run the best validated crowd detector (CrowdHuman-trained YOLO26n) on held-out images and
compare baseline NMS against DIoU-NMS, the one suppression method this project validated as a
real improvement for crowded pedestrian detection (docs/research_log.md, E14-E48). Scoped to
CrowdHuman only -- DIoU-NMS hurts WILDTRACK (E23) and is not used in detector.py.
"""
import argparse
import json
from pathlib import Path
import webbrowser

import torch

from benchmark_nms import calibrate, infer, suppress
from crowd_detection.crowd_detection_view import image_pair_panel, write_report
from crowd_detection.evaluate_crowd_pilot import score_image
from crowd_detection.nms_sweep import load_model

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / 'results/crowd_training/baseline_scaleup5000_seed29/last.pt'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--images', type=int, default=4, help='Number of crowded sample images to show')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/crowd_demo/index.html')
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('CUDA GPU required (run with .venv-gpu)')
    if not args.checkpoint.exists():
        parser.error(f'Checkpoint not found: {args.checkpoint}')

    model = load_model(args.checkpoint)

    # Each method gets its OWN confidence threshold, calibrated to ~70% precision on the
    # (disjoint) development set -- the same protocol used for every validated result in
    # docs/research_log.md. Comparing both methods at one shared fixed threshold is not the
    # same comparison and gives a misleading picture (confirmed directly while building this demo).
    dev_raw, _ = infer(model, 'val')
    thresholds = {}
    for method in ('baseline', 'diou'):
        rows, _ = suppress(dev_raw, method)
        chosen, _ = calibrate(rows)
        thresholds[method] = chosen['threshold']
    print(f"Calibrated thresholds: baseline={thresholds['baseline']:.2f}, diou={thresholds['diou']:.2f}")

    raw, _ = infer(model, 'audit_pooled800')
    manifest = json.loads((ROOT / 'data/crowd_pilot/audit_pooled800.json').read_text())

    # Pick moderately crowded images (a handful of close GT pairs): typical of the held-out set,
    # not the rare extreme-density outliers, which are not representative of the validated average.
    def n_close_pairs(full):
        import numpy as np
        a = np.asarray(full)
        if len(a) < 2:
            return 0
        inter = np.maximum(0, np.minimum(a[:, None, 2:], a[None, :, 2:]) - np.maximum(a[:, None, :2], a[None, :, :2])).prod(-1)
        area = np.maximum(0, a[:, 2:] - a[:, :2]).prod(-1)
        iou = inter / np.maximum(area[:, None] + area[None, :] - inter, 1e-9)
        return int((iou[np.triu_indices(len(a), 1)] >= .1).sum())

    counts = [n_close_pairs(r['full']) for r in raw]
    moderate = [i for i in range(len(raw)) if 3 <= counts[i] <= 20]

    baseline_rows, _ = suppress(raw, 'baseline')
    diou_rows, _ = suppress(raw, 'diou')

    # Show images where the two methods actually disagree, so the mechanism is visible --
    # the aggregate, statistically validated gain (the real evidence) is a pooled average over
    # all 800 held-out images (docs/research_log.md E30/E31/E36-E48), not any single image here.
    def pair_gain(i):
        return (score_image(diou_rows[i], thresholds['diou'])['recovered_pairs']
                - score_image(baseline_rows[i], thresholds['baseline'])['recovered_pairs'])

    ranked = sorted(moderate, key=lambda i: -pair_gain(i))[:args.images]

    panels = []
    totals = dict(baseline_pairs=0, diou_pairs=0, total_pairs=0)
    for i in ranked:
        row = raw[i]
        image_path = ROOT / 'data/crowd_pilot' / manifest[i]['image']
        baseline_boxes = [p[:4] for p in baseline_rows[i]['predictions'] if p[4] >= thresholds['baseline']]
        diou_boxes = [p[:4] for p in diou_rows[i]['predictions'] if p[4] >= thresholds['diou']]
        baseline_stats = score_image(baseline_rows[i], thresholds['baseline'])
        diou_stats = score_image(diou_rows[i], thresholds['diou'])
        totals['baseline_pairs'] += baseline_stats['recovered_pairs']
        totals['diou_pairs'] += diou_stats['recovered_pairs']
        totals['total_pairs'] += baseline_stats['pairs']
        panels.append(image_pair_panel(row['id'], image_path, baseline_boxes, diou_boxes, baseline_stats, diou_stats))
        print(f"{row['id']}: baseline recovers {baseline_stats['recovered_pairs']}/{baseline_stats['pairs']} close pairs, "
              f"DIoU-NMS recovers {diou_stats['recovered_pairs']}/{diou_stats['pairs']}")

    report = write_report(args.output, args.checkpoint.parent.name, panels, totals)
    print(f'\nReport: {report}')
    if not args.no_open and not webbrowser.open(report.as_uri()):
        print('Open index.html in your browser manually.')


if __name__ == '__main__':
    main()
