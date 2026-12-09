"""Build GT-track gait embeddings for the full 400-frame WILDTRACK cameras-1-2
sequence (not just the 32-frame default clip), for reuse in appearance+gait fusion
tests against the D36/D36-v2 fine-tuned appearance encoder. Reuses
gt_track_matching_eval.build_gt_tracks unchanged -- same identity-anonymizing
construction, same project evaluation conventions.

Development-set diagnostic. No claim of validated cross-camera identity recognition.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from agents.observer import atomic_json
from gt_track_matching_eval import build_gt_tracks
from reid.gait import GaitSetEncoder, extract_evidence, SilhouetteConfig

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/wildtrack_full_c1c2')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/full_gait_embeddings')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/real_pipeline.json')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    settings = json.loads(args.config.read_text())
    silhouette_config = SilhouetteConfig(**settings['silhouette'])
    manifest = json.loads((args.data / 'manifest.json').read_text())
    frames, cameras = manifest['frames'], manifest['cameras']
    filename_fps = manifest.get('filename_fps', 10)

    tracks, rows, people_per_camera = build_gt_tracks(args.data, cameras, frames, filename_fps)
    print(f'{sum(people_per_camera.values())} (camera, person) track-instances built', flush=True)

    tracks, _evidence, evidence_metadata = extract_evidence(
        tracks, rows, ROOT, args.output, args.device, silhouette_config, gait_normalization=True)
    gait_encoder = GaitSetEncoder(ROOT / settings['gait']['checkpoint'], args.device)
    tracks, gait_metadata = gait_encoder.enrich(tracks, silhouette_config.min_masks, silhouette_config.min_span_seconds)

    atomic_json(args.output / 'local_tracks.json', [asdict(t) for t in tracks])
    atomic_json(args.output / 'summary.json', dict(
        people_per_camera=people_per_camera, tracks=len(tracks),
        tracks_with_embedding=sum(t.embedding is not None for t in tracks),
        silhouette=evidence_metadata, gait=gait_metadata, elapsed_seconds=time.perf_counter() - started))
    print(f'{sum(t.embedding is not None for t in tracks)}/{len(tracks)} tracks with a usable gait embedding '
         f'in {time.perf_counter()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
