"""Compare pretrained pose ankles and box bottoms on a fixed development sample."""

import argparse
from collections import Counter
import copy
import hashlib
import json
import logging
import math
from pathlib import Path

from detection.detector import DetectorConfig, PersonDetector
from geometry import inside_grid, load_calibration, project_box
from geometry_demo import describe, inspect_frame, summarize


def ankle_point(keypoints: list[list[float]], threshold: float = 0.5) -> tuple[float, float] | None:
    """Require both ankles: confidence is a filter, not proof of visibility."""
    if len(keypoints) != 17:
        raise ValueError('Expected 17 COCO keypoints')
    ankles = [keypoints[15], keypoints[16]]
    if any(len(p) != 3 or not all(math.isfinite(v) for v in p) for p in ankles):
        raise ValueError('Ankle coordinates and confidence must be finite')
    if any(p[2] < threshold or not (2 < p[0] < 1918 and 2 < p[1] < 1078) for p in ankles):
        return None
    return (ankles[0][0] + ankles[1][0]) / 2, (ankles[0][1] + ankles[1][1]) / 2


def infer(root: Path, output: Path) -> dict:
    from importlib.metadata import version
    manifest_path = root / 'data/analysis_sample/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    fingerprint = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    path = output / 'pose_cache.json'
    if path.exists():
        cache = json.loads(path.read_text())
        if cache.get('complete') and cache['sample_manifest_sha256'] == fingerprint:
            return cache
    detector = PersonDetector(DetectorConfig('yolo26n-pose.pt', 0.25, 1280, 'cpu'), root)
    if detector.model.task != 'pose':
        raise ValueError('A pose model is required')
    cache = dict(complete=False, sample_manifest_sha256=fingerprint, frames=manifest['frames'],
                 config=dict(model='yolo26n-pose.pt', confidence=0.25, image_size=1280, device='cpu'),
                 weights_sha256=hashlib.sha256(detector.weights.read_bytes()).hexdigest(),
                 ultralytics=version('ultralytics'), torch=version('torch'), records=[])
    for frame in manifest['frames']:
        for camera in (1, 2):
            image = root / f'data/analysis_sample/images/C{camera}/{frame:08d}.png'
            result = detector.model.predict(str(image), conf=0.25, imgsz=1280, device='cpu', verbose=False, save=False)[0]
            entries = sorted(zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(),
                                 result.keypoints.data.cpu().tolist()), key=lambda x: (-x[1], tuple(x[0])))
            predictions = [dict(detection_id=i, bbox=b, confidence=s, keypoints=k)
                           for i, (b, s, k) in enumerate(entries, 1)]
            cache['records'].append(dict(frame=frame, camera=camera, predictions=predictions))
            path.write_text(json.dumps(cache, indent=2))
            logging.info('Pose frame %08d C%d: %d detections', frame, camera, len(predictions))
    cache['complete'] = True
    path.write_text(json.dumps(cache, indent=2))
    return cache


def nearest_audit(frames: list[dict], radius: float = 1.0) -> dict:
    """Directed nearest neighbor, not one-to-one; reference labels only score results."""
    outcomes = Counter()
    for frame in frames:
        first, second = [[d for d in c['detections'] if d['ground'] is not None] for c in frame['cameras']]
        for a in first:
            if not second:
                outcomes['abstained'] += 1
                continue
            b = min(second, key=lambda d: (math.dist(a['ground'], d['ground']), d['detection_id']))
            if math.dist(a['ground'], b['ground']) > radius:
                outcomes['abstained'] += 1
            elif a['evaluation_reference_id'] is None or b['evaluation_reference_id'] is None:
                outcomes['unknown'] += 1
            else:
                outcomes['correct' if a['evaluation_reference_id'] == b['evaluation_reference_id'] else 'wrong'] += 1
    return {k: outcomes[k] for k in ('correct', 'wrong', 'unknown', 'abstained')}


def errors_by_reference(frames: list[dict]) -> dict:
    return {(f['frame'], c['camera'], d['evaluation_reference_id']): d['error_m']
            for f in frames for c in f['cameras'] for d in c['detections'] if d['error_m'] is not None}


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ankle-confidence', type=float, default=0.5)
    parser.add_argument('--output', type=Path, default=root / 'results/pose')
    args = parser.parse_args()
    if not 0 <= args.ankle_confidence <= 1:
        parser.error('Ankle confidence must be in [0,1]')
    args.output.mkdir(parents=True, exist_ok=True)
    cache = infer(root, args.output)
    sample = root / 'data/analysis_sample'
    baseline_cache = json.loads((root / 'results/failure_analysis/nano_1280.json').read_text())
    if not baseline_cache['complete'] or baseline_cache['sample_manifest_sha256'] != cache['sample_manifest_sha256']:
        raise ValueError('Baseline and pose must use the same completed sample')
    baseline = [inspect_frame(root, sample, baseline_cache['records'], f, 0.25, 0.5, 2) for f in cache['frames']]
    boxes = [inspect_frame(root, sample, cache['records'], f, 0.25, 0.5, 2) for f in cache['frames']]
    ankles = copy.deepcopy(boxes)
    for frame in ankles:
        for camera in frame['cameras']:
            projection = load_calibration(root / 'data/calibration', camera['camera'])
            record = next(r for r in cache['records'] if r['frame'] == frame['frame'] and r['camera'] == camera['camera'])
            keypoints = {p['detection_id']: p['keypoints'] for p in record['predictions']}
            for d in camera['detections']:
                d['ankles'] = keypoints[d['detection_id']][15:17]
                pixel = ankle_point(keypoints[d['detection_id']], args.ankle_confidence)
                # Hold border exclusion fixed for the within-pose comparison.
                border = project_box(projection, d['bbox'])['status'] == 'border-truncated'
                d.update(ground=None, error_m=None, status='border-truncated' if border else 'ankles-withheld')
                if pixel is not None and not border:
                    try:
                        ground = projection.to_ground(pixel)
                        d.update(pixel=pixel, ground=ground, status='inside-grid' if inside_grid(ground) else 'outside-grid')
                        identity = d['evaluation_reference_id']
                        if identity is not None:
                            d['error_m'] = math.dist(ground, frame['reference_positions'][identity])
                    except ValueError:
                        d['status'] = 'invalid-ground-ray'
            # Hide withheld dots rather than drawing a box-bottom as if it were an ankle.
        pairs = [{d['evaluation_reference_id']: d for d in c['detections']
                  if d['ground'] is not None and d['evaluation_reference_id'] is not None} for c in frame['cameras']]
        frame['cross_camera'] = [dict(evaluation_reference_id=k,
             distance_m=math.dist(pairs[0][k]['ground'], pairs[1][k]['ground'])) for k in sorted(pairs[0].keys() & pairs[1].keys())]
    methods = dict(detector_box=baseline, pose_box=boxes, pose_ankles=ankles)
    errors = {name: errors_by_reference(frames) for name, frames in methods.items()}
    common = set.intersection(*(set(e) for e in errors.values()))
    same_pose = errors['pose_box'].keys() & errors['pose_ankles'].keys()
    summary = {name: dict(**summarize(frames), nearest_within_1m=nearest_audit(frames),
                common_reference_error_m=describe([errors[name][k] for k in sorted(common)])) for name, frames in methods.items()}
    paired = dict(count=len(same_pose), box=describe([errors['pose_box'][k] for k in same_pose]),
                  ankles=describe([errors['pose_ankles'][k] for k in same_pose]),
                  improved=sum(errors['pose_ankles'][k] < errors['pose_box'][k] for k in same_pose))
    controlled_boxes = copy.deepcopy(boxes)
    for box_frame, ankle_frame in zip(controlled_boxes, ankles):
        for box_camera, ankle_camera in zip(box_frame['cameras'], ankle_frame['cameras']):
            usable = {d['detection_id'] for d in ankle_camera['detections'] if d['ground'] is not None}
            box_camera['detections'] = [d for d in box_camera['detections'] if d['detection_id'] in usable]
    paired['same_candidates_nearest_within_1m'] = dict(box=nearest_audit(controlled_boxes), ankles=nearest_audit(ankles))
    metadata = dict(ankle_confidence=args.ankle_confidence, confidence=0.25, evaluation_iou=0.5, border_margin_px=2,
                    sample_manifest_sha256=cache['sample_manifest_sha256'], pose_weights_sha256=cache['weights_sha256'],
                    baseline_weights_sha256=baseline_cache['weights_sha256'],
                    calibration_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in (root/'data/calibration').glob('*.xml')})
    (args.output / 'comparison.json').write_text(json.dumps(dict(metadata=metadata, summary=summary, paired_pose=paired, methods=methods), indent=2))
    from views.pose_view import write_comparison
    write_comparison(args.output, methods, summary, paired, sample, metadata)
    print(json.dumps(dict(summary=summary, paired_pose=paired), indent=2))


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    main()
