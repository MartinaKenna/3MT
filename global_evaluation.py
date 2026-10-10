"""Frame-level cross-camera link diagnostics downstream of all inference."""
from collections import Counter
from itertools import combinations


def evaluate_links(groups, rows, evaluation):
    membership = {tuple(key):g.identity_id for g in groups for key in g.members}
    matched, refs, observed = {}, {}, {}
    for row in evaluation['per_frame']:
        if row.get('annotated') is False:continue
        frame, camera = row['frame'], row['camera']
        matched[frame,camera] = {m['track_id']:m['reference_id'] for m in row['matches']}
        refs[frame,camera] = {r['reference_id'] for r in row['references']}
    for row in rows:
        observed[row['frame'],row['camera']] = [t['local_track_id'] for t in row['tracks']]
    counts = Counter(correct=0, incorrect=0, unevaluable=0, reference_pairs=0, matched_reference_pairs=0)
    events = []
    cameras = sorted({r['camera'] for r in rows})
    for frame in sorted({r['frame'] for r in rows}):
        for ca,cb in combinations(cameras,2):
            if (frame,ca) not in matched or (frame,cb) not in matched:continue
            ma,mb = matched.get((frame,ca),{}),matched.get((frame,cb),{})
            counts['reference_pairs'] += len(refs.get((frame,ca),set()) & refs.get((frame,cb),set()))
            counts['matched_reference_pairs'] += len(set(ma.values()) & set(mb.values()))
            for a in observed.get((frame,ca),[]):
                for b in observed.get((frame,cb),[]):
                    if membership[(ca,a)] != membership[(cb,b)]: continue
                    state = 'unevaluable' if a not in ma or b not in mb else 'correct' if ma[a]==mb[b] else 'incorrect'
                    counts[state] += 1
                    events.append(dict(frame=frame,pair=((ca,a),(cb,b)),status=state))
    evaluated = counts['correct']+counts['incorrect']
    return dict(counts=dict(counts), conditional_precision=counts['correct']/evaluated if evaluated else None,
        reference_pair_recall=counts['correct']/counts['reference_pairs'] if counts['reference_pairs'] else None,
        events=events, note='IoU-conditioned frame links, not IDF1/HOTA. Unevaluable links remain unknown, not true positives. Recall includes detection/tracking misses.')


if __name__ == '__main__':
    import argparse
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from agents.observer import atomic_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    read = lambda name: json.loads((args.run/f'{name}.json').read_text())
    groups = [SimpleNamespace(**g) for g in read('workspace')['identity_views'][0]['groups']]
    result = evaluate_links(groups,read('tracked_frames'),read('evaluation'))
    atomic_json(args.run/'frame_links.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='events'},indent=2))
