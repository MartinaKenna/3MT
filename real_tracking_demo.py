"""Run real YOLO detections through BoT-SORT and the existing camera workspace."""

import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.yolo'))

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import inspect
import json
import logging
import time
import webbrowser

import numpy as np
import torch
from ultralytics.trackers import byte_tracker, bot_sort

from agents.camera_agent import CameraAgent
from reid.appearance import AppearanceSubsequenceScorer, ZScoreFusedScorer, compute_camera_bias
from agents.models import CoordinationConfig
from detection.detector import Detection, DetectorConfig, PersonDetector
from reid.gait import GaitSetEncoder, GaitSetSubsequenceScorer
from geometry import load_calibration, project_box
from tracking.local_tracking import BoTSortAdapter, TrackingConfig
from agents.matcher import MatcherAgent
from agents.observer import ObserverAgent, atomic_json, snapshot
from reid.appearance import PersonAppearance, CHECKPOINT_SHA256
from tracking.sequence_matching import TrajectoryGate, SilhouetteSequenceScorer
from reid.gait import extract_evidence, SilhouetteConfig
from reid.gait import SynchronizedGaitScorer
from tracking.track_segments import SegmentConfig, split_tracks
from tracking.tracking_evaluation import evaluate_tracking, evaluate_identity_groups
from views.tracking_view import write_tracking_report
from agents.workspace import TupleCentre


def detect_and_track(data: Path, output: Path, detector_config: DetectorConfig,
                     tracking_config: TrackingConfig, appearance_encoder=None) -> tuple[list, list[dict], dict]:
    torch.set_num_threads(8)
    manifest = json.loads((data / 'manifest.json').read_text())
    frames, cameras = manifest['frames'], manifest['cameras']
    if len(frames) < 2 or frames != sorted(set(frames)):
        raise ValueError('Require a sorted sequence of unique frames')
    steps = {b-a for a, b in zip(frames, frames[1:])}
    if len(steps) != 1:
        raise ValueError('This tracker adapter requires constant frame spacing')
    filename_fps = manifest.get('filename_fps', 10)
    expected_hashes = {f['file']:f['sha256'] for f in manifest['files']}
    weights = ROOT / 'weights' / detector_config.model
    detector = None
    if not weights.is_file():
        detector = PersonDetector(detector_config, ROOT)
    weights_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    signature = dict(detector=asdict(detector_config), weights_sha256=weights_hash,
                     ultralytics=version('ultralytics'), torch=version('torch'))
    cache_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    cache_root = Path(os.environ.get('TRACKING_CACHE_DIR', str(ROOT / 'results/tracking_cache')))
    cache = cache_root / cache_id
    cache.mkdir(parents=True, exist_ok=True)
    trackers = {c: BoTSortAdapter(c, tracking_config, use_appearance=appearance_encoder is not None) for c in cameras}
    projections = {c:load_calibration(ROOT / 'data/calibration', c) for c in cameras}
    rows, inference_seconds, cache_hits = [], [], 0
    started = time.perf_counter()
    appearance_seconds = 0.
    for frame in frames:
        name = f'{frame:08d}'
        for camera in cameras:
            relative = f'images/C{camera}/{name}.png'
            image = data / relative
            image_hash = hashlib.sha256(image.read_bytes()).hexdigest()
            if image_hash != expected_hashes[relative]:
                raise ValueError(f'Input does not match its manifest: {image}')
            cached_file = cache / f'C{camera}-{name}.json'
            cached = json.loads(cached_file.read_text()) if cached_file.exists() else None
            if cached is not None and cached['image_sha256'] == image_hash and cached['signature'] == signature:
                detections = [Detection(d['detection_id'], tuple(d['bbox']), d['confidence']) for d in cached['detections']]
                cache_hits += 1
            else:
                if detector is None:
                    detector = PersonDetector(detector_config, ROOT)
                t0 = time.perf_counter()
                detections, speed = detector.detect(image)
                seconds = time.perf_counter()-t0
                inference_seconds.append(seconds)
                atomic_json(cached_file, dict(image_sha256=image_hash, signature=signature,
                    detections=[asdict(d) for d in detections], speed_ms=speed, inference_seconds=seconds))
            t0 = time.perf_counter()
            features = None if appearance_encoder is None else appearance_encoder.encode(image, detections)
            appearance_seconds += time.perf_counter()-t0 if appearance_encoder else 0
            t0 = time.perf_counter()
            observed = trackers[camera].update(name, frame / filename_fps, detections, features=features)
            rows.append(dict(frame=name, camera=camera, timestamp=frame/filename_fps,
                             image=str(image.resolve()), image_sha256=image_hash,
                             detections=[asdict(d) for d in detections],
                             tracks=[asdict(t) for t in observed], tracking_seconds=time.perf_counter()-t0))
        print(f'Tracked frame {name}', flush=True)
    tracks = []
    for camera, tracker in trackers.items():
        for track in tracker.completed_tracks():
            samples = []
            for sample in track.samples:
                position = project_box(projections[camera], sample.bbox)
                samples.append(replace(sample, ground_xy=position['ground'] if position['status']=='inside-grid' else None))
            tracks.append(replace(track, samples=tuple(samples)))
    metadata = dict(detector=signature, tracker=asdict(tracking_config),
        input_manifest_sha256=hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest(),
        frames=len(frames), images=len(rows), sample_fps=filename_fps/next(iter(steps)),
        camera_ids=cameras, cache_hits=cache_hits, fresh_inference_images=len(inference_seconds),
        fresh_inference_seconds=sum(inference_seconds), tracking_seconds=sum(r['tracking_seconds'] for r in rows),
        appearance_seconds=appearance_seconds, person_reid=appearance_encoder is not None,
        processing_seconds=time.perf_counter()-started, device=detector_config.device,
        gpu=torch.cuda.get_device_name(int(detector_config.device)) if detector_config.device.isdigit() and torch.cuda.is_available() else None,
        note='Observed detector boxes carry BoT-SORT IDs. No predicted-only boxes. GMC disabled; optional OSNet ReID is reported separately. Sampling is 2 fps for the default clip.')
    metadata['tracker_source_sha256'] = {module.__name__:hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
                                         for module in (byte_tracker, bot_sort)}
    atomic_json(output / 'tracked_frames.json', rows)
    atomic_json(output / 'local_tracks.json', [asdict(t) for t in tracks])
    return tracks, rows, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/tracking_sequence')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/real_pipeline.json')
    parser.add_argument('--device', help='Override configured device, e.g. 0 or cpu')
    parser.add_argument('--tracking-only', action='store_true', help='Skip silhouette extraction and identity matching')
    parser.add_argument('--no-open', action='store_true')
    parser.add_argument('--segment-config', type=Path, help='Optional experimental appearance continuity guard JSON')
    parser.add_argument('--person-reid', action='store_true', help='Use pretrained OSNet person appearance for local BoT-SORT tracking')
    parser.add_argument('--synchronized-matcher', action='store_true', help='Experimental GaitSet comparison on exact shared timestamps only')
    parser.add_argument('--appearance-identity', action='store_true',
                         help='Experimental: add a camera-bias-corrected OSNet appearance signal to the Matcher, '
                              'fused with GaitSet via per-scorer z-score normalization when GaitSet is also active '
                              '(see docs/research_log.md D07). Development-set evidence, not a validated accuracy claim.')
    parser.add_argument('--camera-bias-mode', choices=['percam', 'raw'], default='percam',
                         help='With --appearance-identity: "percam" (default) applies the existing per-camera bias '
                              'correction; "raw" disables it (empty bias dict), for a controlled association-time '
                              'comparison (see docs/mot_research_program.md C15 Gate 5).')
    parser.add_argument('--appearance-checkpoint', type=Path,
                         help='Override the OSNet checkpoint used by --person-reid/--appearance-identity '
                              '(default: weights/osnet-msmt17.pt, the pinned pretrained checkpoint). Pass a '
                              'fine-tuned checkpoint (e.g. weights/osnet-wildtrack-finetuned-v2.pt, see '
                              'docs/research_log.md D37/D42) to test it in the live pipeline; its SHA-256 is not '
                              'pinned, so the known-checkpoint verification is skipped for a custom path.')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    settings = json.loads(args.config.read_text())
    if set(settings) != {'schema_version', 'detector', 'tracker', 'silhouette', 'coordination', 'geometry', 'gait'} or settings['schema_version'] != 1:
        parser.error('Unsupported real pipeline configuration')
    if args.device:
        settings['detector']['device'] = args.device
    detector_config, tracker_config = DetectorConfig(**settings['detector']), TrackingConfig(**settings['tracker'])
    coordination_config = CoordinationConfig(**settings['coordination'])
    gate = TrajectoryGate(**settings['geometry'])
    silhouette_config = SilhouetteConfig(**settings['silhouette'])
    if settings['gait']['backend'] not in ('gaitset', 'silhouette_moments'):
        parser.error('Choose gaitset or silhouette_moments as the explicit embedding backend')
    if args.synchronized_matcher and (args.tracking_only or settings['gait']['backend'] != 'gaitset'):
        parser.error('--synchronized-matcher requires the active gaitset backend')
    output = args.output or ROOT/'results/real_tracking'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists() and any(output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    output.mkdir(parents=True, exist_ok=True)
    segment_settings = None if args.segment_config is None else json.loads(args.segment_config.read_text())
    atomic_json(output/'protocol.json', dict(configuration=settings, tracking_only=args.tracking_only,
        person_reid=args.person_reid, synchronized_matcher=args.synchronized_matcher,
        appearance_identity=args.appearance_identity,
        segment_configuration=segment_settings,
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ('real_tracking_demo.py','tracking/local_tracking.py','reid/gait.py','tracking/sequence_matching.py','agents/coordination.py',
             'agents/matcher.py','agents/observer.py','tracking/tracking_evaluation.py','agents/models.py','agents/workspace.py',
               'prepare_gait_model.py','tracking/track_segments.py','reid/appearance.py','third_party/osnet.py',
               'reid/appearance_tracking.py')},
        note='Development integration, no detector optimization and no validated gait-recognition claim.'))
    appearance_checkpoint = args.appearance_checkpoint or ROOT/'weights/osnet-msmt17.pt'
    appearance_checkpoint_hash = hashlib.sha256(appearance_checkpoint.read_bytes()).hexdigest()
    if args.appearance_checkpoint is None and appearance_checkpoint_hash != CHECKPOINT_SHA256:
        parser.error('Default checkpoint weights/osnet-msmt17.pt does not match its pinned SHA-256')
    appearance_encoder = None
    if args.person_reid:
        appearance_encoder = PersonAppearance(appearance_checkpoint, detector_config.device,
                                              verify=args.appearance_checkpoint is None)
    tracks, rows, metadata = detect_and_track(args.data, output, detector_config, tracker_config, appearance_encoder)
    if appearance_encoder:
        metadata['person_reid_checkpoint_sha256'] = appearance_checkpoint_hash
    matcher_appearance_encoder = appearance_encoder
    if args.appearance_identity and matcher_appearance_encoder is None:
        matcher_appearance_encoder = PersonAppearance(appearance_checkpoint, detector_config.device,
                                                      verify=args.appearance_checkpoint is None)
        metadata['appearance_identity_checkpoint_sha256'] = appearance_checkpoint_hash
    if args.segment_config:
        segment_config = SegmentConfig(**segment_settings)
        atomic_json(output/'unsegmented_tracks.json', [asdict(t) for t in tracks])
        tracks, rows, segment_metadata = split_tracks(tracks, rows, segment_config)
        atomic_json(output/'track_segments.json', segment_metadata)
        atomic_json(output/'tracked_frames.json', rows)
        atomic_json(output/'local_tracks.json', [asdict(t) for t in tracks])
        metadata['segmentation_guard'] = segment_metadata
    evidence, evidence_metadata = {}, None
    gait_encoder, gait_metadata = None, None
    if not args.tracking_only:
        use_gaitset = settings['gait']['backend'] == 'gaitset'
        tracks, evidence, evidence_metadata = extract_evidence(tracks, rows, ROOT, output, detector_config.device, silhouette_config, use_gaitset)
        if use_gaitset:
            gait_encoder = GaitSetEncoder(ROOT/settings['gait']['checkpoint'], detector_config.device)
            tracks, gait_metadata = gait_encoder.enrich(tracks, silhouette_config.min_masks, silhouette_config.min_span_seconds)
            for track in tracks:
                evidence[f'{track.camera_id}/{track.local_track_id}']['status'] = (
                    'Pretrained GaitSet embedding available; transfer accuracy unvalidated.' if track.embedding else 'Insufficient silhouette sequence; no embedding fabricated.')
        atomic_json(output/'local_tracks.json', [asdict(t) for t in tracks])
    workspace = TupleCentre()
    observer = ObserverAgent(workspace, output/'observer')
    agents = []
    for camera in metadata['camera_ids']:
        agent = CameraAgent(camera, workspace, coordination=coordination_config, pair_gate=gate)
        agents.append(agent)
        for track in tracks:
            if track.camera_id == camera:
                agent.receive_track(track)
        observer.poll(f'Camera {camera}: published completed real tracks')
    for agent in agents:
        agent.compare_tracks()
        agent.refresh_identity_view()
        observer.poll(f'Camera {agent.camera_id}: formed local beliefs from available evidence')
    if gait_encoder:
        scorer = GaitSetSubsequenceScorer(gait_encoder, silhouette_config.min_masks)
        if args.synchronized_matcher:
            scorer = SynchronizedGaitScorer(gait_encoder, silhouette_config.min_masks, silhouette_config.min_span_seconds)
    else:
        scorer = SilhouetteSequenceScorer(min_shared_masks=gate.min_shared_samples)
    appearance_identity_metadata = None
    if args.appearance_identity:
        camera_bias = compute_camera_bias(tracks, matcher_appearance_encoder, args.data)
        if args.camera_bias_mode == 'raw':
            camera_bias = {}
        appearance_scorer = AppearanceSubsequenceScorer(matcher_appearance_encoder, args.data, camera_bias=camera_bias)
        if gait_encoder:
            fused = ZScoreFusedScorer([scorer, appearance_scorer], combine='max')
            fused.calibrate(tracks)
            scorer = fused
        else:
            scorer = appearance_scorer
        appearance_identity_metadata = dict(
            camera_bias_mode=args.camera_bias_mode,
            camera_bias_norm={str(camera): float(np.linalg.norm(vector)) for camera, vector in camera_bias.items()},
            fused_with_gait=gait_encoder is not None,
            note='Camera-bias-corrected OSNet appearance identity signal, unvalidated beyond the '
                 'development-set diagnostic in docs/research_log.md D07. No WILDTRACK identity label '
                 'was used to compute the camera bias or to train any model weight.')
    matcher = MatcherAgent(workspace, scorer)
    matcher_started = time.perf_counter()
    matcher.poll()
    matcher_seconds = time.perf_counter() - matcher_started
    if hasattr(scorer, 'diagnostics'):
        atomic_json(output/'matcher_evidence.json', scorer.diagnostics)
    observer.poll('Matcher published real silhouette-sequence comparisons or abstentions')
    for agent in agents:
        agent.consume_matcher_results()
    for agent in agents:
        agent.refresh_identity_view()
    observer.poll('All cameras refreshed identity hypotheses')
    views = workspace.inspect_identity_views()
    if len(views) != len(agents) or any(v.groups != views[0].groups or v.conflicts != views[0].conflicts
            or v.evidence_revision != workspace.identity_revision for v in views):
        raise RuntimeError('Camera identity views did not converge on the current evidence')
    revision, calls = workspace.revision, scorer.calls
    matcher.poll()
    for agent in agents:
        agent.compare_tracks()
        agent.consume_matcher_results()
        agent.refresh_identity_view()
    if workspace.revision != revision or scorer.calls != calls or observer.poll() is not None:
        raise RuntimeError('Unchanged evidence must not cause repeated decisions or inference')
    coordination = snapshot(workspace, 'Final real-data workspace')
    atomic_json(output/'workspace.json', coordination)
    input_manifest = json.loads((args.data/'manifest.json').read_text())
    annotation_frames = input_manifest.get('annotation_frames')
    evaluation = evaluate_tracking(rows, args.data, annotation_frames=None if annotation_frames is None else set(annotation_frames))
    metadata['evaluation_images'] = sum(r.get('annotated',True) for r in evaluation['per_frame'])
    evaluation['cross_camera'] = evaluate_identity_groups(workspace.inspect_identity_views()[0].groups, evaluation)
    atomic_json(output/'evaluation.json', evaluation)
    metadata.update(tracks=len(tracks), tracks_per_camera={str(c):sum(t.camera_id==c for t in tracks) for c in metadata['camera_ids']})
    identity_note = ('Pretrained CASIA-E GaitSet, geometric gates and a subsequence-comparison Matcher. WILDTRACK transfer and thresholds are not validated.' if gait_encoder
                     else 'Geometrically gated silhouette-shape hypotheses. This baseline is not GaitSet or validated gait recognition.')
    if args.tracking_only:
        identity_note = 'Tracking-only run. No silhouettes, identity embeddings or cross-camera matching.'
    if args.appearance_identity:
        identity_note += ' Fused with a camera-bias-corrected OSNet appearance signal (D07, unvalidated beyond development).'
    metadata.update(configuration=settings, silhouette=evidence_metadata, gait=gait_metadata, matcher_calls=scorer.calls,
                    matcher_seconds=matcher_seconds, matcher_backend=scorer.name, views_converged=True, idle_poll_idempotent=True,
                    identity_note=identity_note, appearance_identity=appearance_identity_metadata,
                    cross_camera_diagnostic=evaluation['cross_camera'], tracking_only=args.tracking_only)
    atomic_json(output/'run.json', metadata)
    report = write_tracking_report(output/'index.html', rows, tracks, evaluation, metadata, coordination, evidence)
    if args.output is None:
        (ROOT/'results/real_tracking/index.html').write_bytes(report.read_bytes())
    print(json.dumps(metadata, indent=2), flush=True)
    if not args.no_open:
        webbrowser.open(report.resolve().as_uri())


if __name__ == '__main__':
    main()
