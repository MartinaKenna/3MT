"""Re-run D34's oracle-tracking isolation protocol, swapping gait for the fine-tuned
appearance encoder (D37's best checkpoint, weights/osnet-wildtrack-finetuned-v2.pt),
to directly answer the question D36-D38 left open: does the fine-tuned signal
produce any genuinely accepted cross-camera link, under the same oracle-tracking
isolation and the same unchanged thresholds as D34's gait-only baseline (0/43
accepted)?

Both coordination stages use the same appearance scorer -- the CameraAgent's own
local belief filtering (similarity_scorer=...) and the Matcher's scoring -- exactly
mirroring D34's end-to-end gait setup (gait populated LocalTrack.embedding, used at
both stages). Thresholds are the project's unchanged configs/real_pipeline.json
values; this is a measurement, not a search for a threshold that produces links.

Development-set diagnostic. No claim of validated cross-camera identity recognition.
"""

import argparse
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
import time

from agents.camera_agent import CameraAgent
from agents.matcher import MatcherAgent
from agents.models import CoordinationConfig
from agents.observer import ObserverAgent, atomic_json, snapshot
from agents.workspace import TupleCentre
from finetune_appearance_wildtrack import collect_crops, split_identities
from gt_track_matching_eval import build_gt_tracks, candidate_funnel
from reid.appearance import AppearanceSubsequenceScorer, PersonAppearance, compute_camera_bias
from tracking.sequence_matching import TrajectoryGate
from tracking.tracking_evaluation import evaluate_tracking, evaluate_identity_groups

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/tracking_sequence')
    parser.add_argument('--full-data', type=Path, default=ROOT / 'data/wildtrack_full_c1c2',
                        help='Used only to recompute which identities were held out of fine-tuning '
                             '(D42\'s lesson: the headline accepted-link count must be restricted to '
                             'these, never reported for the full, leakage-contaminated clip alone).')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/real_pipeline.json')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/osnet-wildtrack-finetuned-v2.pt')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--camera-bias', action='store_true',
                        help='Apply per-camera bias correction (D20-D29), estimated from these same '
                             'tracks since there is no separate dev pool here -- report this as a limitation.')
    parser.add_argument('--assignment', choices=['independent', 'hungarian', 'clustering'], default='independent',
                        help='Matcher decision rule: "independent" (default, unchanged) accepts/rejects '
                             'each candidate pair on its own; "hungarian" resolves each camera pair\'s '
                             'candidates as one global one-to-one assignment (see docs/research_log.md '
                             'D44/D48, agents/assignment.py); "clustering" resolves the whole batch as one '
                             'average-linkage clustering problem, not split by camera pair (see the MTMC '
                             'literature review, agents/clustering.py).')
    parser.add_argument('--cluster-threshold', type=float, default=None,
                        help='Merge-stopping similarity for --assignment clustering; defaults to this '
                             'config\'s matcher_acceptance so independent/hungarian/clustering agree on '
                             'what counts as similar enough, unless set explicitly for a dedicated sweep.')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    settings = json.loads(args.config.read_text())
    coordination_config = CoordinationConfig(**settings['coordination'])
    gate = TrajectoryGate(**settings['geometry'])

    manifest = json.loads((args.data / 'manifest.json').read_text())
    frames, cameras = manifest['frames'], manifest['cameras']
    filename_fps = manifest.get('filename_fps', 10)
    tracks, rows, people_per_camera = build_gt_tracks(args.data, cameras, frames, filename_fps)
    atomic_json(args.output / 'tracked_frames.json', rows)

    encoder = PersonAppearance(args.checkpoint, args.device, verify=False)
    camera_bias = compute_camera_bias(tracks, encoder, args.data) if args.camera_bias else {}
    scorer = AppearanceSubsequenceScorer(encoder, args.data, camera_bias=camera_bias)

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
        observer.poll(f'Camera {camera}: published perfect GT-derived tracks')
    for agent in agents:
        agent.compare_tracks()
        agent.refresh_identity_view()
    observer.poll('Cameras formed local beliefs from GT-perfect tracks using the fine-tuned appearance encoder')

    cluster_threshold = args.cluster_threshold if args.cluster_threshold is not None else coordination_config.matcher_acceptance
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
    coordination = snapshot(workspace, 'Final GT-track workspace (fine-tuned appearance)')
    atomic_json(args.output / 'workspace.json', coordination)

    evaluation = evaluate_tracking(rows, args.data)
    evaluation['cross_camera'] = evaluate_identity_groups(views[0].groups, evaluation)
    labels = {(q['camera'], q['track_id']): q['dominant_reference'] for q in evaluation['track_quality']
             if q['matched_samples'] >= 3 and q['purity'] >= .8}
    funnel = candidate_funnel(workspace, labels)
    atomic_json(args.output / 'evaluation.json', evaluation)

    # Real score distribution for true vs false candidate pairs -- used afterward
    # to pick an honest Matcher threshold for the live pipeline, not fitted here.
    scored_pairs = []
    for result in workspace.inspect_results():
        (c1, t1), (c2, t2) = result.pair
        ref1, ref2 = labels.get((c1, t1)), labels.get((c2, t2))
        true_pair = ref1 is not None and ref1 == ref2
        scored_pairs.append(dict(pair=result.pair, score=result.score, reason=result.reason, true_pair=true_pair))

    # D42's lesson: this clip's identities mostly overlap the fine-tuning TRAIN set, so
    # the funnel's full-clip accepted count above is leakage-contaminated and must never
    # stand alone. Restrict to the held-out TEST identities (same split/seed as fine-tuning).
    by_person = collect_crops(args.full_data, (1, 2))
    _, test_ids = split_identities(by_person, (1, 2), 3, .7, 0)
    test_identities = set(test_ids)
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

    metadata = dict(
        schema_version=1, note=__doc__.strip(), checkpoint=str(args.checkpoint),
        camera_bias_applied=args.camera_bias, assignment=args.assignment, cluster_threshold=cluster_threshold,
        people_per_camera=people_per_camera, tracks=len(tracks),
        matcher_calls=scorer.calls, matcher_seconds=matcher_seconds, matcher_backend=scorer.name,
        cross_camera_diagnostic=evaluation['cross_camera'], candidate_funnel=funnel,
        held_out_true_pairs=len(true_pairs_heldout), held_out_accepted=len(heldout_accepted),
        held_out_false_links=len(heldout_false_links),
        held_out_true_pairs_list=sorted(true_pairs_heldout), held_out_accepted_list=sorted(heldout_accepted),
        scored_pairs=scored_pairs, elapsed_seconds=time.perf_counter() - started)
    atomic_json(args.output / 'run.json', metadata)
    print(json.dumps({k: v for k, v in metadata.items() if k != 'scored_pairs'}, indent=2, default=str), flush=True)
    print(f'{len(scored_pairs)} scored pairs ({sum(p["true_pair"] for p in scored_pairs)} true)', flush=True)


if __name__ == '__main__':
    main()
