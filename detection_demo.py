"""Run real person detection on two WILDTRACK images and inspect it locally."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path
import webbrowser

from agents.camera_agent import CameraAgent
from annotations import load_annotations
from views.detection_view import camera_panel, write_report
from detection.detector import DetectorConfig, PersonDetector
from detection.evaluation import evaluate
from agents.models import CameraInput
from agents.workspace import TupleCentre


def main() -> None:
    root = Path(__file__).resolve().parent
    defaults = DetectorConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=defaults.model)
    parser.add_argument('--conf', type=float, default=defaults.confidence)
    parser.add_argument('--imgsz', type=int, default=defaults.image_size)
    parser.add_argument('--device', default=defaults.device)
    parser.add_argument('--eval-iou', type=float, default=0.5)
    parser.add_argument('--annotations', type=Path, default=root / 'data/00000000.json')
    parser.add_argument('--images', type=Path, default=root / 'data/images')
    parser.add_argument('--cameras', type=int, nargs=2, choices=range(1, 8), default=[1, 2])
    parser.add_argument('--output-dir', type=Path, default=root / 'results/detection')
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        if args.cameras[0] == args.cameras[1]:
            raise ValueError('Choose two different cameras')
        config = DetectorConfig(args.model, args.conf, args.imgsz, args.device)
        evaluate([], [], args.eval_iou)  # Validate before loading the model.
        annotations = load_annotations(args.annotations)
        image_paths = [args.images / f'C{c}' / f'{args.annotations.stem}.png' for c in args.cameras]
        from visualize import png_data
        for path in image_paths:
            png_data(path)  # Fail before downloading weights if images are missing or mismatched.
        detector = PersonDetector(config, root)
        metadata = dict(model=args.model, confidence=args.conf, image_size=args.imgsz, device=args.device,
                        evaluation_iou=args.eval_iou, frame=args.annotations.stem,
                        ultralytics=version('ultralytics'), torch=version('torch'),
                        weights_sha256=hashlib.sha256(detector.weights.read_bytes()).hexdigest())
        workspace = TupleCentre()
        panels, camera_results = [], []
        for camera, image in zip(args.cameras, image_paths):
            predictions, speed = detector.detect(image)
            agent = CameraAgent(camera, workspace)
            for prediction in predictions:
                # Preserve detector's fractional pixel coordinates; no reference identity enters the agent.
                agent.receive(CameraInput(args.annotations.stem, camera, prediction.bbox))
            references = [a for a in annotations if a.camera_id == camera and a.intersects_image(1920, 1080)]
            evaluation = evaluate(predictions, references, args.eval_iou)
            panels.append(camera_panel(camera, image, predictions, references, evaluation))
            camera_results.append(dict(camera_id=camera, image=str(image.resolve()),
                                       image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                                       predictions=[asdict(p) for p in predictions],
                                       evaluation=asdict(evaluation), reference_count=len(references),
                                       precision=evaluation.precision, recall=evaluation.recall, speed_ms=speed))
            print(f'Camera {camera}: {len(references)} GT | {len(predictions)} YOLO | '
                  f'{len(evaluation.matches)} matched | {len(evaluation.missed_reference_ids)} missed | '
                  f'{len(evaluation.unmatched_detection_ids)} unmatched')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / 'detections.json').write_text(json.dumps(dict(metadata=metadata, cameras=camera_results), indent=2), encoding='utf-8')
        report = write_report(args.output_dir / 'index.html', args.annotations.stem, panels, metadata)
        print(f'TupleCentre: {len(workspace.inspect())} real detections published; no identity beliefs.')
        print(f'Report: {report}')
        if not args.no_open and not webbrowser.open(report.as_uri()):
            print('Open index.html in your browser manually.')
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
