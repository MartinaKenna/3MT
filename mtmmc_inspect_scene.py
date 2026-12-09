"""First-look inspection of one MTMMC scene tar, mirroring this project's original WILDTRACK
entry point (inspect one frame, print the annotation format, no identity inference). Meant to run
on the remote HPC environment where the scene tar lives (see docs/research_log.md D49) -- reads
members directly from the tar without a full extraction, since scenes are 13-18GB and only a
handful of files are needed for a first look.

Prints: camera list, one ground-truth annotation file's raw format (first lines, unparsed --
MTMMC's own column layout has not yet been confirmed against its paper/readme by this project),
and saves one sample frame per camera for visual inspection.

Development-set reconnaissance only. No identity or tracking claim.
"""

import argparse
from pathlib import Path
import tarfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tar', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-sample-frames-per-camera', type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    with tarfile.open(args.tar, mode='r') as tf:
        cameras = set()
        gt_members = {}
        rgb_samples = {}
        for member in tf:
            parts = member.name.split('/')
            if len(parts) < 3:
                continue
            camera = parts[1]
            cameras.add(camera)
            if len(parts) >= 4 and parts[2] == 'gt' and parts[3] == 'gt.txt':
                gt_members[camera] = member
            elif len(parts) >= 4 and parts[2] == 'rgb' and member.isfile():
                rgb_samples.setdefault(camera, []).append(member)

        print(f'Scene: {args.tar.stem}')
        print(f'Cameras found: {sorted(cameras)}')

        for camera in sorted(gt_members):
            member = gt_members[camera]
            content = tf.extractfile(member).read().decode('utf-8', errors='replace')
            lines = content.splitlines()
            print(f'\n--- {camera}/gt/gt.txt: {len(lines)} lines, first 5 raw (unparsed) ---')
            for line in lines[:5]:
                print(line)

        for camera, members in sorted(rgb_samples.items()):
            picks = members[:args.max_sample_frames_per_camera]
            for member in picks:
                dest = args.output / camera / Path(member.name).name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as source, open(dest, 'wb') as out:
                    out.write(source.read())
            print(f'{camera}: {len(members)} rgb frames total, saved {len(picks)} sample(s) to {args.output / camera}')


if __name__ == '__main__':
    main()
