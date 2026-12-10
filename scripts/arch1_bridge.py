"""Feed real per-camera tracks (YOLO detections + OSNet embeddings, from a completed
threemt run) into this project's own agents/ architecture (CameraAgent -> MatcherAgent ->
ObserverAgent), and compare the resulting cross-camera identity groups against ground
truth person IDs.

This is a one-off pilot bridge, not a change to agents/ itself: it reads each camera's
tracklets.db (trackletrecord + detectionrecord), produced by threemt's camera service,
averages each track's per-detection OSNet embeddings into one track embedding, and
publishes LocalTrack objects through the normal agents/ public API -- no agents/ code
is modified or bypassed.

Ground-truth check: for each resulting identity group with 2+ members, maps each member
LocalTrack back to a GT person ID (majority IoU-vote across the track's samples against
the dataset's gt.txt), and counts the group correct only if every member agrees on one
person ID. This is a lightweight sanity check, not an IDF1/MOTA computation.
"""

import argparse
import math
import sqlite3
import struct
from pathlib import Path

from arch1.camera.camera_agent import CameraAgent
from arch1.matcher.matcher import MatcherAgent
from arch1.models import LocalTrack, TrackSample, cosine_similarity
from arch1.tuple_center.workspace import TupleCentre


class RealEmbeddingScorer:
    """Cosine similarity on real OSNet track embeddings, clipped (not linearly remapped)
    into [0, 1] as `MatchResult.score` requires.

    A naive (cos+1)/2 remap wastes half the output range on cosine<0, a region that never
    occurs for trained ReID embeddings (same- and different-person pairs are both
    comfortably positive -- see docs/research_log.md D131/D132), which compresses the
    actually-informative band and leaves `matcher_acceptance` effectively *laxer* than
    `review_threshold` on real data (raw-cosine equivalent 0.60 vs 0.65) even though the
    Matcher is meant to be the stricter, final check. Clipping instead of rescaling keeps
    the raw cosine value's meaning intact above zero, so `matcher_acceptance` compares
    against the same scale `review_threshold`/`local_acceptance` already use.
    """

    name = 'real_osnet_cosine'

    def score(self, first: LocalTrack, second: LocalTrack) -> float:
        return max(0.0, cosine_similarity(first.embedding, second.embedding))


def read_camera_tracks(db_path: Path, camera_int_id: int) -> tuple[LocalTrack, ...]:
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    tracks = []
    tracklets = cur.execute('SELECT track_id, start_frame, end_frame FROM trackletrecord').fetchall()
    for track_id, start_frame, end_frame in tracklets:
        detail_cur = conn.cursor()
        rows = detail_cur.execute(
            'SELECT frame, x1, y1, x2, y2, embedding FROM detectionrecord '
            'WHERE track_id = ? ORDER BY frame', (track_id,)).fetchall()
        if not rows:
            continue
        embeddings, samples = [], []
        for frame, x1, y1, x2, y2, emb_blob in rows:
            dim = len(emb_blob) // 4
            embeddings.append(struct.unpack(f'{dim}f', emb_blob))
            samples.append((frame, (x1, y1, x2, y2)))
        dim = len(embeddings[0])
        mean = tuple(math.fsum(e[i] for e in embeddings) / len(embeddings) for i in range(dim))
        track_samples = tuple(TrackSample(str(frame), float(frame), bbox) for frame, bbox in samples)
        tracks.append(LocalTrack(camera_int_id, track_id + 1, float(start_frame), float(end_frame),
                                  mean, track_samples, embedding_kind='real_osnet_mean'))
    conn.close()
    return tuple(tracks)


def load_gt(gt_path: Path) -> dict[int, list[tuple[int, tuple[float, float, float, float]]]]:
    """Parse 'frame,person_id,x,y,w,h' rows into {frame: [(person_id, bbox_xyxy), ...]}."""
    by_frame: dict[int, list] = {}
    for line in Path(gt_path).read_text().splitlines():
        if not line.strip():
            continue
        frame, pid, x, y, w, h = (float(v) for v in line.split(','))
        by_frame.setdefault(int(frame), []).append((int(pid), (x, y, x + w, y + h)))
    return by_frame


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def track_gt_person_id(track: LocalTrack, gt_by_frame: dict, min_iou: float = 0.3) -> int | None:
    votes: dict[int, int] = {}
    for sample in track.samples:
        frame = int(sample.frame_id)
        for pid, box in gt_by_frame.get(frame, []):
            if iou(sample.bbox, box) >= min_iou:
                votes[pid] = votes.get(pid, 0) + 1
    return max(votes, key=votes.get) if votes else None


def write_tuple_store(path: Path, groups: tuple, camera_names: dict[int, str]) -> None:
    """Write an `identity(camera_id, track_id, global_id)` table in the same schema
    threemt's own `scripts/evaluate.py` reads from `output_dir/tuple-store.db`, so
    Architecture 1's resolved identity groups can be scored with the exact same
    IDF1/MOTA computation already used for every other number in docs/research_log.md
    -- a real, directly comparable metric instead of a bespoke correctness check.
    `track_id` must be the raw 0-indexed id threemt's own tracklets.db uses, not this
    bridge's internal `local_track_id` (which is that raw id + 1, for agents/models.py's
    own positive-int requirement).
    """
    conn = sqlite3.connect(str(path))
    conn.execute('CREATE TABLE identity (camera_id TEXT, track_id INTEGER, global_id INTEGER)')
    for global_id, group in enumerate(groups):
        for camera_int_id, local_track_id in group.members:
            conn.execute('INSERT INTO identity VALUES (?, ?, ?)',
                        (camera_names[camera_int_id], local_track_id - 1, global_id))
    conn.commit()
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('bridge_dir', type=Path, help='Directory with <camera>_tracklets.db and <camera>_gt.txt')
    parser.add_argument('--cameras', nargs='+', default=['terrace1_c0', 'terrace1_c1', 'terrace1_c2', 'terrace1_c3'])
    parser.add_argument('--write-tuple-store', type=Path, default=None,
                        help='Write identity groups as a tuple-store.db for scripts/evaluate.py')
    args = parser.parse_args()

    ws = TupleCentre()
    agents, gt_by_camera = {}, {}
    for i, cam_name in enumerate(args.cameras, start=1):
        agents[i] = CameraAgent(i, ws)
        for track in read_camera_tracks(args.bridge_dir / f'{cam_name}_tracklets.db', i):
            agents[i].receive_track(track)
        gt_by_camera[i] = load_gt(args.bridge_dir / f'{cam_name}_gt.txt')

    total_requests = sum(len(agent.compare_tracks()) for agent in agents.values())
    results = MatcherAgent(ws, RealEmbeddingScorer()).poll()
    for agent in agents.values():
        agent.consume_matcher_results()
    views = [agent.refresh_identity_view() for agent in agents.values()]

    print(f'Tracks per camera: {[len(ws.inspect_tracks(i)) for i in agents]}')
    print(f'Cross-camera match requests: {total_requests}')
    print(f'Matcher results: {len(results)}')

    groups = views[0].groups
    print(f'Identity groups formed: {len(groups)}')
    correct, total_multicam = 0, 0
    for group in groups:
        if len(group.members) < 2:
            continue
        total_multicam += 1
        pids = {track_gt_person_id(ws.get_track(key), gt_by_camera[key[0]]) for key in group.members}
        is_correct = len(pids) == 1 and None not in pids
        correct += is_correct
        print(f'  group {group.identity_id}: members={group.members} GT person_ids={pids} correct={is_correct}')
    if total_multicam:
        print(f'Cross-camera groups correct: {correct}/{total_multicam}')
    else:
        print('No cross-camera (multi-member) identity groups were formed.')

    if args.write_tuple_store is not None:
        camera_names = {i: name for i, name in enumerate(args.cameras, start=1)}
        write_tuple_store(args.write_tuple_store, groups, camera_names)
        print(f'Wrote tuple-store.db ({len(groups)} global identities) to {args.write_tuple_store}')


if __name__ == '__main__':
    main()
