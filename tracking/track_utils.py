"""LocalTrack lifecycle helpers: scenario loading and same-camera fragment repair.

Merged from the former track_io/track_repair modules -- both are small, pure-data
utilities around LocalTrack with no shared code beyond the model, but together
they are still a handful of lines, so one file is simpler than two.
"""

from dataclasses import replace
import json
import math
from pathlib import Path

from agents.matcher import MockPairScorer
from agents.models import LocalTrack, TrackSample, TrackPair, canonical_pair, cosine_similarity


def load_scenario(path: Path) -> tuple[tuple[LocalTrack, ...], dict[TrackPair, float]]:
    """Return typed tracks and explicit mock scores, independent of WILDTRACK."""
    document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict) or set(document) != {'schema_version', 'simulated', 'tracks', 'mock_scores'}:
        raise ValueError('Scenario requires exactly schema_version, simulated, tracks and mock_scores')
    if type(document['schema_version']) is not int or document['schema_version'] != 1 or document['simulated'] is not True:
        raise ValueError('This runner accepts schema version 1 simulated scenarios only')
    tracks = []
    try:
        for record in document['tracks']:
            record = dict(record)
            record['samples'] = tuple(TrackSample(**sample) for sample in record.get('samples', []))
            tracks.append(LocalTrack(**record))
        keys = {t.key for t in tracks}
        if len(keys) != len(tracks):
            raise ValueError('Scenario track keys must be unique')
        if len({t.camera_id for t in tracks}) < 2:
            raise ValueError('A coordination scenario needs at least two cameras')
        scores = {}
        for row in document['mock_scores']:
            if set(row) != {'pair', 'score'} or len(row['pair']) != 2:
                raise ValueError('A mock score needs a pair and a score')
            pair = canonical_pair(*(tuple(key) for key in row['pair']))
            if pair in scores or any(key not in keys for key in pair) or pair[0][0] == pair[1][0]:
                raise ValueError('Mock score pairs must be distinct cross-camera pairs of known tracks')
            scores[pair] = row['score']
        MockPairScorer(scores)  # Validate score range before running agents.
    except (KeyError, TypeError) as exc:
        raise ValueError(f'Invalid scenario format: {exc}') from exc
    return tuple(tracks), scores


# --- same-camera fragment repair, identity-blind ------------------------------------------

def _compatible(first: LocalTrack, second: LocalTrack, max_gap: float, minimum_similarity: float,
                maximum_velocity_ratio: float) -> bool:
    if first.camera_id != second.camera_id or first.end_time >= second.start_time:
        return False
    if second.start_time - first.end_time > max_gap:
        return False
    if first.embedding is None or second.embedding is None:
        return False
    if first.embedding_kind != second.embedding_kind:
        return False
    if cosine_similarity(first.embedding, second.embedding) < minimum_similarity:
        return False
    if len(first.samples) >= 2 and len(second.samples) >= 2:
        def velocity(samples):
            a,b=samples[-2],samples[-1]
            dt=max(b.timestamp-a.timestamp,1e-6)
            return ((b.bbox[0]+b.bbox[2]-a.bbox[0]-a.bbox[2])/(2*dt),
                    (b.bbox[1]+b.bbox[3]-a.bbox[1]-a.bbox[3])/(2*dt))
        v1,v2=velocity(first.samples),velocity(second.samples[:2])
        n1=math.hypot(*v1); n2=math.hypot(*v2)
        if n1>1e-3 and n2>1e-3:
            if v1[0]*v2[0]+v1[1]*v2[1] < 0 or max(n1,n2)/min(n1,n2) > maximum_velocity_ratio:
                return False
    return True


def merge_fragments(tracks: list[LocalTrack], *, max_gap: float = 1.0,
                    minimum_similarity: float = .82, maximum_velocity_ratio: float = 3.0) -> tuple[list[LocalTrack], list[dict]]:
    """Merge only temporally adjacent, appearance-compatible fragments.

    The function does not use reference labels and never merges overlapping
    tracks. New IDs are allocated per camera and a lineage report is returned.
    """
    if max_gap <= 0 or not math.isfinite(max_gap):
        raise ValueError('max_gap must be positive and finite')
    if not 0 < minimum_similarity <= 1 or not math.isfinite(minimum_similarity):
        raise ValueError('minimum_similarity must be in (0, 1]')
    pending = sorted(tracks, key=lambda t: (t.camera_id, t.start_time, t.local_track_id))
    merged: list[LocalTrack] = []
    lineage: list[dict] = []
    for track in pending:
        candidate_index = next((i for i, prior in reversed(list(enumerate(merged)))
                if _compatible(prior, track, max_gap, minimum_similarity, maximum_velocity_ratio)), None)
        if candidate_index is not None:
            previous = merged.pop(candidate_index)
            samples = previous.samples + track.samples
            # Mean of unit vectors, then normalize through LocalTrack validation.
            vector = tuple((a + b) / 2 for a, b in zip(previous.embedding, track.embedding))
            norm = math.sqrt(sum(x * x for x in vector))
            vector = tuple(x / norm for x in vector) if norm else previous.embedding
            combined = replace(previous, end_time=track.end_time, embedding=vector,
                               samples=samples)
            merged.append(combined)
            lineage.append({'camera': track.camera_id, 'kept_track_id': previous.local_track_id,
                            'merged_track_id': track.local_track_id,
                            'similarity': cosine_similarity(previous.embedding, track.embedding)})
        else:
            merged.append(track)
    return merged, lineage
