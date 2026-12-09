"""Download a consecutive annotated WILDTRACK clip with bounded HTTP ranges."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import zlib

from download_analysis_sample import ARCHIVE, RemoteArchive, read_member
from agents.observer import atomic_json

ROOT = Path(__file__).resolve().parent


def prepare(output: Path, start: int = 0, count: int = 32, step: int = 5,
            cameras: tuple[int, ...] = (1, 2)) -> None:
    if start < 0 or start % 5 or step < 5 or step % 5 or count < 2 or start + (count-1)*step > 1995:
        raise ValueError('Choose at least two annotated frames, multiples of 5 within 0..1995')
    if not cameras or len(set(cameras)) != len(cameras) or any(camera not in range(1, 8) for camera in cameras):
        raise ValueError('Choose distinct WILDTRACK cameras in the range 1..7')
    output.mkdir(parents=True, exist_ok=True)
    frames = list(range(start, start + count*step, step))
    plan = dict(source=ARCHIVE, frames=frames, cameras=list(cameras), filename_fps=10,
                sample_fps=10/step, note='Consecutive annotation instants, not original 60 fps video')
    plan_path = output / 'protocol.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Existing sequence has a different protocol; use another output directory')
    atomic_json(plan_path, plan)
    records = []
    caches = [ROOT / 'data' / name for name in ('tracking_sequence', 'analysis_sample_large',
                                                 'analysis_sample', 'witness_validation')]
    with zipfile.ZipFile(RemoteArchive()) as archive:
        for frame in frames:
            name = f'{frame:08d}'
            members = [(f'annotations_positions/{name}.json', f'annotations/{name}.json')]
            members += [(f'Image_subsets/C{c}/{name}.png', f'images/C{c}/{name}.png') for c in cameras]
            for member, relative in members:
                member = 'Wildtrack_dataset/' + member
                target = output / relative
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    cached = next((root / relative for root in caches if (root / relative).exists()), None)
                    if cached:
                        shutil.copyfile(cached, target)
                    else:
                        # Write only after the full member has passed ZIP validation.
                        target.write_bytes(read_member(archive, member))
                data = target.read_bytes()
                if zlib.crc32(data) != archive.getinfo(member).CRC:
                    raise ValueError(f'CRC mismatch: {target}')
                records.append(dict(file=relative, member=member, sha256=hashlib.sha256(data).hexdigest(), size=len(data)))
            print(f'Sequence frame {name}: verified', flush=True)
    atomic_json(output / 'manifest.json', dict(**plan, files=records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/tracking_sequence')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=32)
    parser.add_argument('--step', type=int, default=5)
    parser.add_argument('--cameras', type=int, nargs='+', default=[1, 2],
                        help='WILDTRACK camera IDs, for example: --cameras 1 2 3')
    args = parser.parse_args()
    prepare(args.output, args.start, args.count, args.step, tuple(args.cameras))
