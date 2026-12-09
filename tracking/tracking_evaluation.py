"""GT-only tracking diagnostics. These counts are not official IDF1/HOTA."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from annotations import load_annotations
from detection.detector import Detection
from detection.evaluation import evaluate


def evaluate_tracking(rows: list[dict], data: Path, iou: float = .5, annotation_frames: set[int] | None = None) -> dict:
    last_id, previous_visible_match, ever_matched = {}, {}, set()
    votes = defaultdict(Counter)
    summaries = defaultdict(Counter)
    details = []
    annotations = {}
    for row in sorted(rows, key=lambda r: (r['frame'], r['camera'])):
        frame, camera = row['frame'], row['camera']
        if annotation_frames is not None and int(frame) not in annotation_frames:
            details.append(dict(frame=frame,camera=camera,annotated=False,matches=[],references=[],missed=[],unmatched=[],id_changes=[]))
            continue
        if frame not in annotations:
            annotations[frame] = load_annotations(data / 'annotations' / f'{frame}.json')
        refs = [r for r in annotations[frame] if r.camera_id == camera and r.intersects_image(1920, 1080)]
        predictions = [Detection(d['local_track_id'], tuple(d['bbox']), d['confidence']) for d in row['tracks']]
        result = evaluate(predictions, refs, iou)
        metrics = summaries[camera]
        metrics.update(gt=len(refs), predicted=len(predictions), matched=len(result.matches),
                       missed=len(result.missed_reference_ids), unmatched=len(result.unmatched_detection_ids))
        matches = {m.reference_id: m for m in result.matches}
        events = []
        for ref in refs:
            key = camera, ref.person_id
            if ref.person_id in matches:
                match = matches[ref.person_id]
                if key in last_id and last_id[key] != match.detection_id:
                    metrics['id_changes'] += 1
                    events.append(dict(reference_id=ref.person_id, before=last_id[key], after=match.detection_id))
                if key in ever_matched and previous_visible_match.get(key) is False:
                    metrics['reacquisitions_after_miss'] += 1
                last_id[key] = match.detection_id
                previous_visible_match[key] = True
                ever_matched.add(key)
                votes[(camera, match.detection_id)][ref.person_id] += 1
            else:
                previous_visible_match[key] = False
        details.append(dict(frame=frame, camera=camera, matches=[dict(track_id=m.detection_id,
            reference_id=m.reference_id, iou=m.iou) for m in result.matches],
            references=[dict(reference_id=r.person_id, bbox=r.bbox) for r in refs],
            missed=list(result.missed_reference_ids), unmatched=list(result.unmatched_detection_ids), id_changes=events))
    track_quality = [dict(camera=camera, track_id=track, matched_samples=sum(counts.values()),
                         dominant_reference=counts.most_common(1)[0][0],
                         purity=counts.most_common(1)[0][1] / sum(counts.values()), reference_counts=dict(counts))
                     for (camera, track), counts in sorted(votes.items())]
    return dict(iou=iou, per_camera={str(c):dict(values) for c, values in sorted(summaries.items())},
                per_frame=details, track_quality=track_quality,
                note='Greedy IoU-conditioned diagnostics, not official IDF1/HOTA. ID changes compare successive matched appearances, including gaps. Purity excludes unmatched samples. WILDTRACK unmatched predictions are not verified false positives.')


def evaluate_identity_groups(groups: list, evaluation: dict) -> dict:
    """Conditional cross-camera check, strictly downstream of association."""
    labels = {(q['camera'], q['track_id']):q['dominant_reference'] for q in evaluation['track_quality']
              if q['matched_samples'] >= 3 and q['purity'] >= .8}
    counts = Counter(same_reference=0, different_reference=0, not_evaluable=0)
    pairs = []
    for group in groups:
        for a, b in combinations(group.members, 2):
            if a[0] == b[0]:
                continue
            state = 'not_evaluable' if a not in labels or b not in labels else 'same_reference' if labels[a] == labels[b] else 'different_reference'
            counts[state] += 1
            pairs.append(dict(pair=(a, b), status=state))
    return dict(counts=counts, pairs=pairs,
                note='Conditional check using dominant GT labels from >=3 IoU matches and >=80% track purity. Not an official identity metric; unevaluable pairs are retained, not counted correct.')
