"""Inspect ground-plane projection using cached detections, without running YOLO."""

import argparse
from collections import Counter
import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np

from annotations import load_annotations
from detection.detector import Detection
from detection.evaluation import evaluate
from geometry import ground_position, load_calibration, project_box
from views.geometry_view import write_page

LOGGER = logging.getLogger(__name__)


def describe(values: list[float]) -> dict:
    return dict(count=len(values), median=float(np.median(values)) if values else None,
                p90=float(np.percentile(values, 90)) if values else None)


def inspect_frame(root: Path, sample: Path, records: list[dict], frame: int,
                  confidence: float, iou: float, border_margin: float) -> dict:
    annotations = sample / f'annotations/{frame:08d}.json'
    positions = {r['personID']: ground_position(r['positionID'])
                 for r in json.loads(annotations.read_text())}
    observations = load_annotations(annotations)
    result = dict(frame=frame, cameras=[], reference_positions=positions, cross_camera=[])
    for camera in (1, 2):
        projection = load_calibration(root / 'data/calibration', camera)
        references = [r for r in observations if r.camera_id == camera and r.intersects_image(1920, 1080)]
        record = next(r for r in records if r['frame'] == frame and r['camera'] == camera)
        detections = [Detection(p['detection_id'], tuple(p['bbox']), p['confidence'])
                      for p in record['predictions'] if p['confidence'] >= confidence]
        matches = {m.detection_id: m for m in evaluate(detections, references, iou).matches}
        reference_rows, detection_rows = [], []
        for reference in references:
            world = positions[reference.person_id]
            try:
                pixel = projection.to_image(world)
                roundtrip = math.dist(projection.to_ground(pixel), world)
            except ValueError:
                pixel, roundtrip = None, None
            foot = project_box(projection, reference.bbox, margin=border_margin)
            reference_rows.append(dict(reference_id=reference.person_id, bbox=reference.bbox,
                world=world, projected_pixel=pixel, roundtrip_m=roundtrip, **foot,
                error_m=math.dist(foot['ground'], world) if foot['ground'] else None))
        for detection in detections:
            foot = project_box(projection, detection.bbox, margin=border_margin)
            match = matches.get(detection.detection_id)
            detection_rows.append(dict(detection_id=detection.detection_id, bbox=detection.bbox,
                confidence=detection.confidence, **foot,
                evaluation_reference_id=match.reference_id if match else None,
                evaluation_iou=match.iou if match else None,
                error_m=math.dist(foot['ground'], positions[match.reference_id])
                if match and foot['ground'] else None))
        result['cameras'].append(dict(camera=camera, references=reference_rows, detections=detection_rows))
        LOGGER.info('Frame %08d C%d: %d YOLO boxes, %d ground projections', frame, camera,
                    len(detection_rows), sum(d['ground'] is not None for d in detection_rows))
    # Reference IDs are used here only for evaluation, never supplied to an agent.
    paired = [{r['evaluation_reference_id']: r for r in c['detections']
               if r['evaluation_reference_id'] is not None and r['ground'] is not None}
              for c in result['cameras']]
    for identity in sorted(paired[0].keys() & paired[1].keys()):
        first, second = paired[0][identity], paired[1][identity]
        result['cross_camera'].append(dict(evaluation_reference_id=identity,
            detection_ids=[first['detection_id'], second['detection_id']],
            distance_m=math.dist(first['ground'], second['ground'])))
    return result


def summarize(frames: list[dict]) -> dict:
    references = [r for f in frames for c in f['cameras'] for r in c['references']]
    predictions = [r for f in frames for c in f['cameras'] for r in c['detections']]
    return dict(frames=len(frames), reference_observations=len(references), detections=len(predictions),
        projection_status=dict(Counter(r['status'] for r in predictions)),
        gt_box_foot_error_m=describe([r['error_m'] for r in references if r['error_m'] is not None]),
        matched_yolo_foot_error_m=describe([r['error_m'] for r in predictions if r['error_m'] is not None]),
        paired_camera_distance_m=describe([p['distance_m'] for f in frames for p in f['cross_camera']]),
        max_algebraic_roundtrip_m=max((r['roundtrip_m'] for r in references if r['roundtrip_m'] is not None), default=None))


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--all', action='store_true', help='Inspect all cached sample frames')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.5, help='Evaluation-only box pairing threshold')
    parser.add_argument('--border-margin', type=float, default=2)
    parser.add_argument('--sample', type=Path, default=root / 'data/analysis_sample')
    parser.add_argument('--cache', type=Path, default=root / 'results/failure_analysis/nano_1280.json')
    parser.add_argument('--output', type=Path, default=root / 'results/geometry')
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or not 0 < args.iou <= 1 or not math.isfinite(args.border_margin) or args.border_margin < 0:
        parser.error('Require confidence in [0,1], IoU in (0,1], and finite nonnegative border margin')
    cache = json.loads(args.cache.read_text())
    calibration_manifest = json.loads((root / 'data/calibration/manifest.json').read_text())
    for item in calibration_manifest['files']:
        content = (root / 'data/calibration' / item['file']).read_bytes()
        if hashlib.sha256(content).hexdigest() != item['sha256']:
            parser.error(f"Calibration file does not match its source manifest: {item['file']}")
    manifest = args.sample / 'manifest.json'
    if not cache.get('complete') or cache['sample_manifest_sha256'] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        parser.error('The completed detection cache must correspond to this sample manifest')
    if args.conf < cache['config']['confidence']:
        parser.error('Requested confidence is below the cached candidate threshold')
    frames = cache['frames'] if args.all else [args.frame]
    if any(f not in cache['frames'] for f in frames):
        parser.error('Requested frame is not in the detection cache')
    for frame in frames:
        if any(sum(r['camera'] == c and r['frame'] == frame for r in cache['records']) != 1 for c in (1, 2)):
            parser.error('Each frame must contain exactly one record for each camera')
    results = [inspect_frame(root, args.sample, cache['records'], f, args.conf, args.iou, args.border_margin) for f in frames]
    summary = summarize(results)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(confidence=args.conf, evaluation_iou=args.iou, border_margin_px=args.border_margin,
                    detection_config=cache['config'], cache_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest(),
                    calibration=calibration_manifest)
    (args.output / 'projection.json').write_text(json.dumps(dict(metadata=metadata, summary=summary, frames=results), indent=2), encoding='utf-8')
    for result in results:
        write_page(args.output / f"{result['frame']:08d}.html", result, args.sample, frames, summary, metadata)
    (args.output / 'index.html').write_bytes((args.output / f'{frames[0]:08d}.html').read_bytes())
    print(json.dumps(summary, indent=2))
    print(f"Open {args.output / 'index.html'}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    main()
