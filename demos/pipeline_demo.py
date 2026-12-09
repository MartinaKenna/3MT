"""Run the complete 3MT coordination loop with explicitly simulated tracks."""

import argparse
import hashlib
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform
import time
import webbrowser

from agents.camera_agent import CameraAgent
from agents.models import CoordinationConfig
from agents.matcher import MatcherAgent, MockPairScorer
from agents.observer import ObserverAgent, atomic_json
from agents.models import LocalTrack, TrackSample
from agents.workspace import TupleCentre

ROOT = Path(__file__).resolve().parent.parent


def synthetic_tracks() -> tuple[LocalTrack, ...]:
    """Independent local IDs and hand-written embeddings; no dataset GT is read."""
    settings = [
        (1, 1, (1., 0., 0.), 100, 190),
        (1, 2, (0., 1., 0.), 285, 150),
        (1, 3, (0., 0., 1.), 465, 180),
        (2, 101, (.99, .04, 0.), 170, 160),
        (2, 102, (0., .8, .6), 370, 195),
        (2, 103, (.6, 0., .8), 510, 135),
    ]
    tracks = []
    for camera, local_id, embedding, x, y in settings:
        samples = tuple(TrackSample(f'sim-{step:03d}', float(step),
                                    (x + 12*step, y - 8*step, x + 12*step + 40, y - 8*step + 95))
                        for step in range(3))
        tracks.append(LocalTrack(camera, local_id, 0., 2., embedding, samples))
    return tuple(tracks)


def run_pipeline(output: Path, config: CoordinationConfig | None = None,
                 mock_default: float = 0.5, tracks: tuple[LocalTrack, ...] | None = None,
                 mock_scores: dict | None = None) -> dict:
    """Run sequential agent polls and save every meaningful stage for replay."""
    config = config or CoordinationConfig()
    default_scenario = tracks is None
    tracks = synthetic_tracks() if default_scenario else tracks
    camera_ids = sorted({t.camera_id for t in tracks})
    if len(camera_ids) < 2 or len({t.key for t in tracks}) != len(tracks):
        raise ValueError('Require unique track keys and at least two cameras')
    if mock_scores is None:
        mock_scores = {((1, 2), (2, 102)): .96, ((1, 3), (2, 103)): .20} if default_scenario else {}
    scorer = MockPairScorer(mock_scores, mock_default)
    if any(any(key not in {t.key for t in tracks} for key in pair) or pair[0][0] == pair[1][0] for pair in mock_scores):
        raise ValueError('Mock score pairs must reference known tracks from different cameras')
    started = time.perf_counter()
    workspace = TupleCentre()
    observer = ObserverAgent(workspace, output)
    cameras = [CameraAgent(c, workspace, coordination=config) for c in camera_ids]
    matcher = MatcherAgent(workspace, scorer)
    observer.poll(f'Start: one workspace, {len(cameras)} cameras, one Matcher, one Observer')
    for camera in cameras:
        for track in tracks:
            if track.camera_id == camera.camera_id:
                camera.receive_track(track)
        count = len(workspace.inspect_tracks(camera.camera_id))
        observer.poll(f'Camera {camera.camera_id} publishes {count} completed local tracks')
    for camera in cameras:
        camera.compare_tracks()
        camera.refresh_identity_view()
        observer.poll(f'Camera {camera.camera_id} compares embeddings and forms its own beliefs')
    # Every camera can inspect evidence published by its peer.
    for camera in cameras:
        camera.refresh_identity_view()
    observer.poll('Cameras inspect shared beliefs before refinement')
    matcher.poll()
    observer.poll('Matcher publishes scores; camera beliefs have not changed yet')
    for camera in cameras:
        camera.consume_matcher_results()
        camera.refresh_identity_view()
        observer.poll(f'Camera {camera.camera_id} consumes Matcher results')
    for camera in cameras:
        camera.refresh_identity_view()
    observer.poll('Final camera views agree')
    before = workspace.revision
    for camera in cameras:
        camera.compare_tracks()
        camera.consume_matcher_results()
        camera.refresh_identity_view()
    matcher.poll()
    if before != workspace.revision or observer.poll('Repeated idle poll') is not None:
        raise AssertionError('Repeated polls must be idempotent')
    views = workspace.inspect_identity_views()
    if any(view.groups != views[0].groups or view.conflicts != views[0].conflicts for view in views):
        raise AssertionError('Final camera projections must agree on the same shared evidence')
    metadata = dict(schema_version=1, simulated=True, configuration=asdict(config),
                    python=platform.python_version(), platform=platform.platform(),
                    sources_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                        ('demos/pipeline_demo.py', 'agents/models.py', 'agents/coordination.py', 'agents/workspace.py',
                         'agents/matcher.py', 'agents/observer.py', 'agents/camera_agent.py')},
                    mock_scores=[dict(pair=pair, score=score) for pair, score in sorted(scorer.scores.items())],
                    mock_default=mock_default, tracks=len(tracks), cameras=len(cameras), camera_ids=camera_ids,
                    matcher_calls=scorer.calls,
                    requests=len(workspace.inspect_requests()), results=len(workspace.inspect_results()),
                    beliefs=len(workspace.inspect_track_beliefs()), groups=len(views[0].groups),
                    linked_groups=sum(len(g.members) > 1 for g in views[0].groups),
                    conflicts=len(views[0].conflicts), views_agree=True, idle_poll_idempotent=True,
                    elapsed_seconds=time.perf_counter()-started,
                    note='Coordination demonstration only. No YOLO, tracking accuracy, gait model or GT labels.')
    atomic_json(output / 'run.json', metadata)
    from views.coordination_view import write_report
    snapshots = [json.loads((output / entry['file']).read_text(encoding='utf-8')) for entry in observer.entries]
    write_report(output / 'index.html', snapshots, metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New or empty run directory; existing runs are preserved')
    parser.add_argument('--no-open', action='store_true')
    parser.add_argument('--local-acceptance', type=float, default=.90)
    parser.add_argument('--review-threshold', type=float, default=.65)
    parser.add_argument('--matcher-acceptance', type=float, default=.80)
    parser.add_argument('--ambiguity-margin', type=float, default=.05)
    parser.add_argument('--max-time-gap', type=float, default=2.)
    parser.add_argument('--mock-default', type=float, default=.5)
    parser.add_argument('--scenario', type=Path, help='Explicit simulated tracks and mock scores as JSON')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        config = CoordinationConfig(args.local_acceptance, args.review_threshold,
                                    args.matcher_acceptance, args.ambiguity_margin, args.max_time_gap)
        output = args.output or ROOT / 'results/pipeline' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        if args.scenario:
            from tracking.track_utils import load_scenario
            tracks, scores = load_scenario(args.scenario)
        else:
            tracks, scores = None, None
        result = run_pipeline(output, config, args.mock_default, tracks, scores)
        report = (output / 'index.html').resolve()
        if args.output is None:
            # The stable shortcut is a complete offline report, not a server redirect.
            (ROOT / 'results/pipeline/index.html').write_bytes(report.read_bytes())
        print(f"SIMULATED: {result['tracks']} tracks, {result['requests']} requests, "
              f"{result['matcher_calls']} Matcher calls, {result['groups']} provisional identity groups.")
        print(f"All camera views agree. Idle polling is idempotent. Report: {report}")
        if not args.no_open:
            webbrowser.open(report.as_uri())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
