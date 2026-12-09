"""First MTMMC inter-camera matching test, same GT-oracle isolation protocol as this project's
WILDTRACK work (gt_appearance_matching_eval.py): perfect per-camera tracks built directly from
MTMMC's own ground truth (frame,person_id,bbox_left,bbox_top,bbox_width,bbox_height CSV, D50/D51),
anonymized before any agent sees them, run through the real CameraAgent/MatcherAgent/TupleCentre
loop with the project's existing fine-tuned WILDTRACK appearance encoder -- a zero-shot,
cross-dataset transfer test, NOT a claim the encoder was trained on MTMMC identities.

Scoped to a frame window (not the full ~7362-frame, 16-camera scene) and up to
--max-frames-per-track sampled frames per track, both to keep a first test tractable and because
this project has no MTMMC camera calibration, so there is no geometric pair_gate here (appearance
+ a frame-count time-gap only). Reads the scene tar directly (one pass: parse every camera's
gt.txt, then extract only the specific (camera, frame) images actually needed for the tracks
built from this window), converting MTMMC's JPEG crops into the images/C{cam}/{frame}.png layout
reid.appearance.AppearanceSubsequenceScorer already expects, so no changes were needed there.

Development-set diagnostic, first look at a dataset this project has not evaluated before. No
identity-recognition accuracy claim; no fine-tuning on MTMMC has happened yet (see
docs/research_log.md D49-D51).
"""

import argparse
from itertools import combinations
import json
from pathlib import Path
import tarfile
import time

from PIL import Image

from agents.camera_agent import CameraAgent
from agents.matcher import MatcherAgent
from agents.models import CoordinationConfig, LocalTrack, TrackSample
from agents.observer import ObserverAgent, atomic_json, snapshot
from agents.workspace import TupleCentre
from reid.appearance import AppearanceSubsequenceScorer, PersonAppearance

ROOT = Path(__file__).resolve().parent


def parse_gt(tar: tarfile.TarFile, cameras: list[int], frame_start: int, frame_end: int,
            image_size: tuple[int, int] = (1920, 1080)):
    """Return {(camera, person_id): [(frame, bbox), ...]} for rows inside [frame_start, frame_end).

    Rows whose box has no positive-area intersection with the (1920, 1080) RGB frame are
    dropped (same intersects_image convention this project already uses for WILDTRACK,
    agents/models.py's Observation.intersects_image) -- real MOT-style ground truth, MTMMC
    included, can carry boxes with zero/negative width or height, or boxes entirely outside
    the visible frame (partial/out-of-view annotations); keeping them crashes the appearance
    encoder on a zero-area crop, caught as a real bug on the first full run rather than
    silently working around it with a try/except at the crop site.
    """
    width_px, height_px = image_size
    rows: dict[tuple[int, int], list] = {}
    dropped = 0
    targets = {f's01/c{cam:02d}/gt/gt.txt': cam for cam in cameras}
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
            if not (frame_start <= frame < frame_end):
                continue
            person = int(parts[1])
            left, top, width, height = (float(v) for v in parts[2:6])
            x1, y1, x2, y2 = left, top, left + width, top + height
            if not (max(0, x1) < min(width_px, x2) and max(0, y1) < min(height_px, y2)):
                dropped += 1
                continue
            rows.setdefault((camera, person), []).append((frame, (x1, y1, x2, y2)))
    if dropped:
        print(f'parse_gt: dropped {dropped} rows with no visible-area intersection with the '
             f'{width_px}x{height_px} frame', flush=True)
    return rows


def sample_evenly(items: list, k: int) -> list:
    if len(items) <= k:
        return items
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tar', type=Path, required=True)
    parser.add_argument('--scene', default='s01')
    parser.add_argument('--cameras', type=int, nargs='+', default=list(range(1, 17)))
    parser.add_argument('--frame-start', type=int, default=1000)
    parser.add_argument('--frame-end', type=int, default=1500)
    parser.add_argument('--min-samples-per-track', type=int, default=3)
    parser.add_argument('--max-frames-per-track', type=int, default=8)
    parser.add_argument('--max-time-gap-frames', type=float, default=15.0,
                        help='Cameras in a scenario are synchronized by frame number '
                             '(D51); this is the only "geometric" gate available without '
                             'MTMMC calibration, expressed in frame units, not seconds.')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/osnet-wildtrack-finetuned-v2.pt')
    parser.add_argument('--matcher-acceptance', type=float, default=0.80)
    parser.add_argument('--assignment', choices=['independent', 'hungarian', 'clustering'], default='independent')
    parser.add_argument('--cluster-threshold', type=float, default=None)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--work-dir', type=Path, required=True,
                        help='Scratch directory for extracted images/C{cam}/{frame}.png; reused '
                             'across runs with the same frame window to avoid re-extracting.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    with tarfile.open(args.tar, mode='r') as tar:
        rows_by_track = parse_gt(tar, args.cameras, args.frame_start, args.frame_end)
    kept = {key: val for key, val in rows_by_track.items() if len(val) >= args.min_samples_per_track}
    print(f'{len(rows_by_track)} (camera,person) tracks in window, {len(kept)} with '
         f'>= {args.min_samples_per_track} samples', flush=True)

    sampled = {key: sample_evenly(sorted(val), args.max_frames_per_track) for key, val in kept.items()}
    needed_images = {(camera, frame) for (camera, _), picks in sampled.items() for frame, _ in picks}
    print(f'{len(needed_images)} distinct (camera,frame) images needed', flush=True)

    def cached_and_valid(path: Path) -> bool:
        """A cached file existing is not enough to trust it -- an interrupted earlier run
        (this network has dropped repeatedly tonight) can leave a truncated PNG behind,
        which a plain .exists() check would happily "reuse" and then crash on later. Caught
        as a real bug on this run, not a hypothetical: fix applies going forward too."""
        if not path.exists() or path.stat().st_size == 0:
            return False
        try:
            with Image.open(path) as probe:
                probe.load()
            return True
        except OSError:
            return False

    extracted = 0
    to_extract = {(camera, frame) for camera, frame in needed_images
                 if not cached_and_valid(args.work_dir / f'images/C{camera}/{frame:08d}.png')}
    if to_extract:
        # Fresh tarfile.open (not reusing the handle parse_gt already advanced to EOF
        # scanning for every camera's gt.txt) -- a real bug caught before an overnight
        # run: reusing the same handle made this loop start scanning from wherever
        # parse_gt stopped, near the end of the archive, and find almost nothing.
        targets = {f's01/c{cam:02d}/rgb/{frame:06d}.jpg': (cam, frame) for cam, frame in to_extract}
        with tarfile.open(args.tar, mode='r') as tar:
            for member in tar:
                if member.name not in targets:
                    continue
                camera, frame = targets[member.name]
                dest = args.work_dir / f'images/C{camera}/{frame:08d}.png'
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source:
                    with Image.open(source) as image:
                        image.convert('RGB').save(dest, format='PNG')
                extracted += 1
    skipped = len(needed_images) - len(to_extract)
    print(f'Extracted {extracted} new images, reused {skipped} already on disk', flush=True)

    # Anonymize: local_track_id is a per-camera sequential index, never the real person_id.
    anon_id: dict[int, dict[int, int]] = {}
    tracks, labels = [], {}
    for (camera, person), picks in sampled.items():
        anon_id.setdefault(camera, {})
        local_id = len(anon_id[camera]) + 1
        anon_id[camera][person] = local_id
        samples = tuple(TrackSample(f'{frame:08d}', float(frame), bbox) for frame, bbox in sorted(picks))
        tracks.append(LocalTrack(camera, local_id, samples[0].timestamp, samples[-1].timestamp,
                                 embedding=None, samples=samples, embedding_kind='unspecified'))
        labels[(camera, local_id)] = person

    coordination_config = CoordinationConfig(
        local_acceptance=1.0, review_threshold=0.65, matcher_acceptance=args.matcher_acceptance,
        ambiguity_margin=0.05, max_time_gap=args.max_time_gap_frames)

    encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
    scorer = AppearanceSubsequenceScorer(encoder, args.work_dir, max_frames_per_track=args.max_frames_per_track)

    cluster_threshold = args.cluster_threshold if args.cluster_threshold is not None else args.matcher_acceptance

    workspace = TupleCentre()
    observer = ObserverAgent(workspace, args.output / 'observer')
    agents = []
    for camera in args.cameras:
        agent = CameraAgent(camera, workspace, coordination=coordination_config, pair_gate=None,
                            similarity_scorer=scorer)
        agents.append(agent)
        for track in tracks:
            if track.camera_id == camera:
                agent.receive_track(track)
        observer.poll(f'Camera {camera}: published GT-derived MTMMC tracks')
    for agent in agents:
        agent.compare_tracks()
        agent.refresh_identity_view()
    observer.poll('Cameras formed local beliefs from GT-perfect MTMMC tracks (zero-shot WILDTRACK encoder)')

    matcher = MatcherAgent(workspace, scorer, assignment=args.assignment, cluster_threshold=cluster_threshold)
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
    coordination = snapshot(workspace, 'Final MTMMC GT-track workspace')
    atomic_json(args.output / 'workspace.json', coordination)

    true_pairs = set()
    by_person: dict[int, list] = {}
    for key, person in labels.items():
        by_person.setdefault(person, []).append(key)
    for members in by_person.values():
        for a, b in combinations(members, 2):
            if a[0] != b[0]:
                true_pairs.add(tuple(sorted((a, b))))

    accepted = set()
    for group in views[0].groups:
        for a, b in combinations(group.members, 2):
            if a[0] != b[0]:
                accepted.add(tuple(sorted((a, b))))
    heldout_accepted = true_pairs & accepted
    false_links = {p for p in accepted if p not in true_pairs}

    scored_pairs = []
    for result in workspace.inspect_results():
        (c1, t1), (c2, t2) = result.pair
        scored_pairs.append(dict(pair=result.pair, score=result.score, reason=result.reason,
                                 true_pair=labels.get((c1, t1)) == labels.get((c2, t2))))

    metadata = dict(
        schema_version=1, note=__doc__.strip(), scene=args.scene, cameras=args.cameras,
        frame_start=args.frame_start, frame_end=args.frame_end, checkpoint=str(args.checkpoint),
        encoder_trained_on='WILDTRACK (zero-shot cross-dataset transfer to MTMMC)',
        assignment=args.assignment, cluster_threshold=cluster_threshold,
        matcher_acceptance=args.matcher_acceptance, max_time_gap_frames=args.max_time_gap_frames,
        tracks=len(tracks), matcher_calls=scorer.calls, matcher_seconds=matcher_seconds,
        true_cross_camera_pairs=len(true_pairs), accepted_links=len(accepted),
        true_accepted=len(heldout_accepted), false_links=len(false_links),
        true_pairs_list=sorted(true_pairs), accepted_list=sorted(accepted),
        false_links_list=sorted(false_links), scored_pairs=scored_pairs,
        elapsed_seconds=time.perf_counter() - started)
    atomic_json(args.output / 'run.json', metadata)
    print(json.dumps({k: v for k, v in metadata.items() if k not in ('scored_pairs', 'true_pairs_list', 'accepted_list')},
                     indent=2, default=str), flush=True)


if __name__ == '__main__':
    main()
