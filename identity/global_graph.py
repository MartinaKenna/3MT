"""Global multi-camera candidate graph with conservative conflict handling.

The graph is an orchestration layer for the existing MatcherAgent evidence. It
does not replace CameraAgents or the TupleCentre: edges are hypotheses and are
selected only when their combined evidence beats the configured threshold and
no already-selected edge creates a same-camera temporal conflict.
"""
from dataclasses import dataclass
import math
from itertools import combinations


@dataclass(frozen=True)
class GraphEdge:
    first: tuple[int, int]
    second: tuple[int, int]
    appearance: float | None
    geometry: float
    temporal: float
    score: float
    state: str = 'candidate'

    @property
    def pair(self):
        return tuple(sorted((self.first, self.second)))


@dataclass(frozen=True)
class GlobalGraphConfig:
    appearance_weight: float = .60
    geometry_weight: float = .25
    temporal_weight: float = .15
    acceptance: float = .68
    margin: float = .05
    require_mutual_best: bool = False

    def __post_init__(self):
        weights=(self.appearance_weight,self.geometry_weight,self.temporal_weight)
        if any(not math.isfinite(x) or x < 0 for x in weights) or sum(weights) <= 0:
            raise ValueError('Graph weights must be finite and have positive sum')
        if not 0 <= self.acceptance <= 1 or not 0 <= self.margin <= 1:
            raise ValueError('Graph thresholds must be in [0, 1]')


def temporal_overlap(first, second) -> float:
    """Return normalized interval overlap, used as a weak temporal cue."""
    overlap=max(0., min(first.end_time,second.end_time)-max(first.start_time,second.start_time))
    union=max(first.end_time,second.end_time)-min(first.start_time,second.start_time)
    return overlap/union if union else 0.


def build_edges(tracks, appearance_entries, geometry_scores=None, config=None):
    config=config or GlobalGraphConfig()
    lookup={t.key:t for t in tracks}; geometry_scores=geometry_scores or {}
    normalizer=config.appearance_weight+config.geometry_weight+config.temporal_weight
    edges=[]
    for pair,entry in appearance_entries.items():
        a,b=pair; first,second=lookup[a],lookup[b]
        appearance=entry.get('score') if isinstance(entry,dict) else entry
        geometry=float(geometry_scores.get(pair,1.0))
        temporal=temporal_overlap(first,second)
        values=[appearance if appearance is not None else 0.,geometry,temporal]
        score=(config.appearance_weight*values[0]+config.geometry_weight*values[1]+config.temporal_weight*values[2])/normalizer
        edges.append(GraphEdge(a,b,appearance,geometry,temporal,float(score)))
    return sorted(edges,key=lambda e:(-e.score,e.pair))


def build_edges_from_beliefs(tracks, beliefs, geometry_scores=None, config=None):
    """Build graph edges from accepted MatcherAgent beliefs only.

    Raw scorer diagnostics are deliberately not accepted here: they can contain
    rejected, ambiguous, or never-requested candidates.  This boundary keeps
    the graph an orchestration layer over the existing agent protocol.
    """
    entries = {}
    for belief in beliefs:
        state = belief.get('state') if isinstance(belief, dict) else getattr(belief, 'state', None)
        if state != 'accepted':
            continue
        pair = belief.get('pair') if isinstance(belief, dict) else getattr(belief, 'pair')
        score = belief.get('matcher_score') if isinstance(belief, dict) else getattr(belief, 'matcher_score', None)
        if score is None:
            score = belief.get('score') if isinstance(belief, dict) else getattr(belief, 'score', None)
        if score is None:
            continue
        canonical = tuple(sorted(tuple(key) for key in pair))
        entries[canonical] = {'score': float(score)}
    return build_edges(tracks, entries, geometry_scores=geometry_scores, config=config)


def select_edges(edges, tracks, config=None):
    """Select compatible edges and return selected, rejected, and conflicts."""
    config=config or GlobalGraphConfig()
    lookup={t.key:t for t in tracks}; selected=[]; rejected=[]; conflicts=[]
    parent={key:key for key in lookup}; members={key:{key} for key in lookup}
    def find(key):
        while parent[key]!=key:
            parent[key]=parent[parent[key]];key=parent[key]
        return key
    def conflict_reason(keys):
        ordered=sorted(keys)
        for i,key in enumerate(ordered):
            first=lookup[key]
            for other_key in ordered[i+1:]:
                second=lookup[other_key]
                if key[0]==other_key[0] and max(first.start_time,second.start_time)<=min(first.end_time,second.end_time):
                    return 'Same-camera tracks overlap in time'
        return None
    best={}
    for edge in edges:
        for key in edge.pair:
            best[key]=max(best.get(key,edge),edge,key=lambda e:e.score)
    for edge in edges:
        if edge.appearance is None or edge.score < config.acceptance:
            rejected.append(edge); continue
        if config.require_mutual_best and (best.get(edge.first) != edge or best.get(edge.second) != edge):
            rejected.append(edge); continue
        left,right=map(find,edge.pair)
        if left==right:
            selected.append(edge)
            continue
        merged=members[left] | members[right]
        reason=conflict_reason(merged)
        if reason:
            rejected.append(edge); conflicts.append((edge,None,reason)); continue
        selected.append(edge)
        parent[right]=left
        members[left]=merged
        del members[right]
    return selected,rejected,conflicts


def groups_from_edges(tracks, selected):
    parent={t.key:t.key for t in tracks}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb: parent[rb]=ra
    for edge in selected: union(*edge.pair)
    groups={}
    for key in parent: groups.setdefault(find(key),[]).append(key)
    return tuple(tuple(sorted(members)) for members in sorted(groups.values()))
