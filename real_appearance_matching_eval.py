"""D42's fine-tuned-appearance Matcher wiring, tested under REAL BoT-SORT tracking
noise instead of D42's oracle (GT-perfect) tracks -- the open question D42 itself
flagged as unresolved.

Reuses real_tracking_demo.detect_and_track for real YOLO26n detection + BoT-SORT
association (no gait, no silhouette extraction needed for an appearance-only
Matcher), then the same CameraAgent/MatcherAgent wiring as
gt_appearance_matching_eval.py: the fine-tuned appearance encoder is used as the
`similarity_scorer` for both the local belief stage and the Matcher.

CRITICAL: this project's default clip (data/tracking_sequence) was confirmed in
D42 to share most of its people with the 189 identities this checkpoint was
fine-tuned on. Evaluation below is restricted to the 81 held-out test identities
(same split, same seed as D36-D42) throughout -- this script does not report an
all-identities number at all, to avoid repeating D42's first mistake.

Development-set diagnostic. No claim of validated cross-camera identity recognition.
"""

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

from agents.camera_agent import CameraAgent
from agents.matcher import MatcherAgent
from agents.models import CoordinationConfig
from agents.observer import ObserverAgent, atomic_json, snapshot
from agents.workspace import TupleCentre
from detection.detector import DetectorConfig
from finetune_appearance_wildtrack import collect_crops, split_identities
from real_tracking_demo import detect_and_track
from reid.appearance import AppearanceSubsequenceScorer, PersonAppearance
from tracking.local_tracking import TrackingConfig
from tracking.sequence_matching import TrajectoryGate
from tracking.tracking_evaluation import evaluate_tracking, evaluate_identity_groups

ROOT = Path(__file__).resolve().parent


def held_out_identities(full_data: Path, seed: int = 0) -> set[int]:
    by_person = collect_crops(full_data, (1, 2))
    _, test_ids = split_identities(by_person, (1, 2), 3, .7, seed)
    return set(test_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/tracking_sequence')
    parser.add_argument('--full-data', type=Path, default=ROOT / 'data/wildtrack_full_c1c2',
                        help='Used only to recompute which identities were held out of fine-tuning.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/real_pipeline.json')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/osnet-wildtrack-finetuned-v2.pt')
    parser.add_argument('--matcher-acceptance', type=float, default=.80,
                        help='D42 calibrated 0.7834 on the train-identity pool; pass that to test it here.')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    test_identities = held_out_identities(args.full_data)
    print(f'{len(test_identities)} held-out test identities (never seen during fine-tuning)', flush=True)

    settings = json.loads(args.config.read_text())
    detector_config = DetectorConfig(**{**settings['detector'], 'device': args.device})
    tracker_config = TrackingConfig(**settings['tracker'])
    coordination_config = CoordinationConfig(**{**settings['coordination'], 'matcher_acceptance': args.matcher_acceptance})
    gate = TrajectoryGate(**settings['geometry'])

    tracks, rows, detect_metadata = detect_and_track(args.data, args.output, detector_config, tracker_config)
    cameras = detect_metadata['camera_ids']

    encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
    scorer = AppearanceSubsequenceScorer(encoder, args.data)

    workspace = TupleCentre()
    observer = ObserverAgent(workspace, args.output / 'observer')
    agents = []
    for camera in cameras:
        agent = CameraAgent(camera, workspace, coordination=coordination_config, pair_gate=gate,
                            similarity_scorer=scorer)
        agents.append(agent)
        for track in tracks:
            if track.camera_id == camera:
                agent.receive_track(track)
        observer.poll(f'Camera {camera}: published real BoT-SORT tracks')
    for agent in agents:
        agent.compare_tracks()
        agent.refresh_identity_view()
    observer.poll('Cameras formed local beliefs from real tracks using the fine-tuned appearance encoder')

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
    coordination = snapshot(workspace, 'Final real-track workspace (fine-tuned appearance)')
    atomic_json(args.output / 'workspace.json', coordination)

    evaluation = evaluate_tracking(rows, args.data)
    evaluation['cross_camera'] = evaluate_identity_groups(views[0].groups, evaluation)
    labels = {(q['camera'], q['track_id']): q['dominant_reference'] for q in evaluation['track_quality']
             if q['matched_samples'] >= 3 and q['purity'] >= .8}
    atomic_json(args.output / 'evaluation.json', evaluation)

    # True cross-camera pairs restricted to held-out identities only (D42's lesson).
    by_ref: dict[int, list] = {}
    for (cam, tid), ref in labels.items():
        by_ref.setdefault(ref, []).append((cam, tid))
    true_pairs_heldout = set()
    for ref, members in by_ref.items():
        if ref not in test_identities:
            continue
        for a, b in combinations(members, 2):
            if a[0] != b[0]:
                true_pairs_heldout.add(tuple(sorted((a, b))))

    accepted = set()
    for group in views[0].groups:
        for a, b in combinations(group.members, 2):
            if a[0] != b[0]:
                accepted.add(tuple(sorted((a, b))))
    heldout_accepted = true_pairs_heldout & accepted
    heldout_false_links = {p for p in accepted if p not in true_pairs_heldout
                           and labels.get(p[0]) is not None and labels.get(p[1]) is not None
                           and (labels.get(p[0]) in test_identities or labels.get(p[1]) in test_identities)}

    scored_pairs = []
    for result in workspace.inspect_results():
        if result.score is None:
            continue
        (c1, t1), (c2, t2) = result.pair
        ref1, ref2 = labels.get((c1, t1)), labels.get((c2, t2))
        scored_pairs.append(dict(pair=result.pair, score=result.score,
                                 true_pair=ref1 is not None and ref1 == ref2,
                                 both_heldout=ref1 in test_identities and ref2 in test_identities))

    metadata = dict(
        schema_version=1, note=__doc__.strip(), checkpoint=str(args.checkpoint),
        matcher_acceptance=args.matcher_acceptance, tracks=len(tracks),
        detection_recall_per_camera={str(c): v for c, v in evaluation['per_camera'].items()},
        matcher_calls=scorer.calls, matcher_seconds=matcher_seconds,
        held_out_true_pairs=len(true_pairs_heldout), held_out_accepted=len(heldout_accepted),
        held_out_false_links=len(heldout_false_links),
        held_out_true_pairs_list=sorted(true_pairs_heldout), held_out_accepted_list=sorted(heldout_accepted),
        scored_pairs=scored_pairs, elapsed_seconds=time.perf_counter() - started)
    atomic_json(args.output / 'run.json', metadata)
    print(json.dumps({k: v for k, v in metadata.items() if k != 'scored_pairs'}, indent=2, default=str), flush=True)


if __name__ == '__main__':
    main()
