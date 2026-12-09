"""Evaluate inter-camera matching alone, isolated from intra-camera tracking error.

Builds LocalTrack objects directly from WILDTRACK ground-truth boxes (perfect
per-camera association: one track per real person per camera, no BoT-SORT), then
runs the same silhouette extraction, GaitSet embedding, CameraAgent/MatcherAgent
coordination and evaluation code as real_tracking_demo.py. Reference identities
never reach the agents or the workspace: each camera's set of GT person ids is
remapped to arbitrary sequential local_track_id values before any LocalTrack is
built, and the GT-identity check happens only afterward, via the project's
existing IoU-based evaluate_tracking/evaluate_identity_groups diagnostics (the
same ones real_tracking_demo.py already uses on noisy BoT-SORT tracks).

Development-set diagnostic, not a validated accuracy claim. GT boxes make this an
oracle-tracking upper bound on the Matcher's own performance, not a measurement of
the real pipeline (that confound is exactly what this isolates away).
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import logging
from pathlib import Path
import time
import webbrowser

from annotations import load_annotations
from agents.camera_agent import CameraAgent
from agents.matcher import MatcherAgent
from agents.models import CoordinationConfig, LocalTrack, TrackSample
from agents.observer import ObserverAgent, atomic_json, snapshot
from agents.workspace import TupleCentre
from geometry import load_calibration, project_box
from reid.gait import extract_evidence, GaitSetEncoder, GaitSetSubsequenceScorer, SilhouetteConfig
from tracking.sequence_matching import TrajectoryGate
from tracking.tracking_evaluation import evaluate_tracking, evaluate_identity_groups

ROOT = Path(__file__).resolve().parent


def build_gt_tracks(data: Path, cameras: list[int], frames: list[int], filename_fps: int):
    """Perfect per-camera tracks from ground truth: one LocalTrack per real person
    per camera. local_track_id is an arbitrary per-camera enumeration index, not
    the dataset personID -- the agents never see which id came from which person."""
    annotations_by_frame = {}
    per_camera_people: dict[int, set[int]] = {c: set() for c in cameras}
    per_person_samples: dict[tuple[int, int], list[tuple[str, float, tuple, int]]] = {}
    projections = {c: load_calibration(ROOT / 'data/calibration', c) for c in cameras}
    for frame in frames:
        name = f'{frame:08d}'
        observations = load_annotations(data / 'annotations' / f'{name}.json')
        annotations_by_frame[name] = observations
        for camera in cameras:
            visible = [o for o in observations if o.camera_id == camera and o.intersects_image(1920, 1080)]
            for o in visible:
                per_camera_people[camera].add(o.person_id)
                per_person_samples.setdefault((camera, o.person_id), []).append(
                    (name, frame / filename_fps, o.bbox, frame))
    anon_id = {camera: {person: index + 1 for index, person in enumerate(sorted(people))}
              for camera, people in per_camera_people.items()}
    tracks, rows_tracks = [], {(camera, f'{frame:08d}'): [] for camera in cameras for frame in frames}
    for (camera, person), samples in per_person_samples.items():
        local_id = anon_id[camera][person]
        samples.sort(key=lambda s: s[1])
        track_samples = []
        for frame_name, timestamp, bbox, _ in samples:
            box = tuple(float(v) for v in bbox)
            position = project_box(projections[camera], box)
            track_samples.append(TrackSample(frame_name, timestamp, box,
                                              ground_xy=position['ground'] if position['status'] == 'inside-grid' else None))
            rows_tracks[(camera, frame_name)].append(dict(local_track_id=local_id, bbox=list(box), confidence=1.0))
        tracks.append(LocalTrack(camera, local_id, track_samples[0].timestamp, track_samples[-1].timestamp,
                                 embedding=None, samples=tuple(track_samples), embedding_kind='unspecified'))
    rows = []
    for camera in cameras:
        for frame in frames:
            name = f'{frame:08d}'
            image = data / f'images/C{camera}/{name}.png'
            rows.append(dict(frame=name, camera=camera, timestamp=frame / filename_fps,
                             image=str(image.resolve()), image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                             tracks=rows_tracks[(camera, name)]))
    return tracks, rows, {str(c): len(p) for c, p in per_camera_people.items()}


def candidate_funnel(workspace, labels: dict) -> dict:
    """Of all true cross-camera same-person pairs identifiable from GT (dominant
    reference label, >=3 matched samples, >=80% purity -- same filter the project's
    own evaluate_identity_groups already uses), how many reached each pipeline stage."""
    by_reference: dict[int, list] = {}
    for (camera, track_id), reference in labels.items():
        by_reference.setdefault(reference, []).append((camera, track_id))
    true_pairs = set()
    for reference, members in by_reference.items():
        for a, b in combinations(members, 2):
            if a[0] != b[0]:
                true_pairs.add(tuple(sorted((a, b))))
    requested = {tuple(sorted(r.pair)) for r in workspace.inspect_requests()}
    accepted = {tuple(sorted(r.pair)) for r in workspace.inspect_results() if r.score is not None}
    final_groups = workspace.inspect_identity_views()[0].groups
    linked = set()
    for group in final_groups:
        for a, b in combinations(group.members, 2):
            if a[0] != b[0]:
                linked.add(tuple(sorted((a, b))))
    return dict(
        true_cross_camera_pairs=len(true_pairs),
        became_matcher_candidate=sum(p in requested for p in true_pairs),
        matcher_did_not_abstain=sum(p in accepted for p in true_pairs),
        ended_up_linked=sum(p in linked for p in true_pairs),
        false_links=sum(p not in true_pairs for p in linked),
        note='true_cross_camera_pairs: GT same-person pairs across cameras, restricted to the >=3-match/>=80%-purity '
             'labels evaluate_identity_groups already requires -- a pair outside that filter cannot be evaluated '
             'either way. false_links: accepted links between tracks with different dominant GT labels.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/tracking_sequence')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/real_pipeline.json')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    settings = json.loads(args.config.read_text())
    coordination_config = CoordinationConfig(**settings['coordination'])
    gate = TrajectoryGate(**settings['geometry'])
    silhouette_config = SilhouetteConfig(**settings['silhouette'])
    output = args.output or ROOT / 'results/gt_matching_eval' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists() and any(output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    output.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.data / 'manifest.json').read_text())
    frames, cameras = manifest['frames'], manifest['cameras']
    filename_fps = manifest.get('filename_fps', 10)
    started = time.perf_counter()
    tracks, rows, people_per_camera = build_gt_tracks(args.data, cameras, frames, filename_fps)
    atomic_json(output / 'tracked_frames.json', rows)
    atomic_json(output / 'gt_tracks_unenriched.json', [asdict(t) for t in tracks])

    tracks, evidence, evidence_metadata = extract_evidence(
        tracks, rows, ROOT, output, args.device, silhouette_config, gait_normalization=True)
    gait_encoder = GaitSetEncoder(ROOT / settings['gait']['checkpoint'], args.device)
    tracks, gait_metadata = gait_encoder.enrich(tracks, silhouette_config.min_masks, silhouette_config.min_span_seconds)
    atomic_json(output / 'local_tracks.json', [asdict(t) for t in tracks])

    workspace = TupleCentre()
    observer = ObserverAgent(workspace, output / 'observer')
    agents = []
    for camera in cameras:
        agent = CameraAgent(camera, workspace, coordination=coordination_config, pair_gate=gate)
        agents.append(agent)
        for track in tracks:
            if track.camera_id == camera:
                agent.receive_track(track)
        observer.poll(f'Camera {camera}: published perfect GT-derived tracks')
    for agent in agents:
        agent.compare_tracks()
        agent.refresh_identity_view()
    observer.poll('Cameras formed local beliefs from GT-perfect tracks')
    scorer = GaitSetSubsequenceScorer(gait_encoder, silhouette_config.min_masks)
    matcher = MatcherAgent(workspace, scorer)
    matcher_started = time.perf_counter()
    matcher.poll()
    matcher_seconds = time.perf_counter() - matcher_started
    observer.poll('Matcher scored every requested pair')
    for agent in agents:
        agent.consume_matcher_results()
    for agent in agents:
        agent.refresh_identity_view()
    observer.poll('All cameras refreshed identity hypotheses')
    views = workspace.inspect_identity_views()
    if len(views) != len(agents) or any(v.groups != views[0].groups or v.conflicts != views[0].conflicts
            or v.evidence_revision != workspace.identity_revision for v in views):
        raise RuntimeError('Camera identity views did not converge on the current evidence')
    coordination = snapshot(workspace, 'Final GT-track workspace')
    atomic_json(output / 'workspace.json', coordination)

    evaluation = evaluate_tracking(rows, args.data)
    evaluation['cross_camera'] = evaluate_identity_groups(views[0].groups, evaluation)
    labels = {(q['camera'], q['track_id']): q['dominant_reference'] for q in evaluation['track_quality']
             if q['matched_samples'] >= 3 and q['purity'] >= .8}
    funnel = candidate_funnel(workspace, labels)
    atomic_json(output / 'evaluation.json', evaluation)

    metadata = dict(
        schema_version=1, note=__doc__.strip(),
        people_per_camera=people_per_camera, tracks=len(tracks),
        tracks_with_embedding=sum(t.embedding is not None for t in tracks),
        silhouette=evidence_metadata, gait=gait_metadata,
        matcher_calls=scorer.calls, matcher_seconds=matcher_seconds, matcher_backend=scorer.name,
        cross_camera_diagnostic=evaluation['cross_camera'], candidate_funnel=funnel,
        elapsed_seconds=time.perf_counter() - started)
    atomic_json(output / 'run.json', metadata)
    print(json.dumps(metadata, indent=2, default=str), flush=True)


if __name__ == '__main__':
    main()
