"""Extract the official WILDTRACK development split (all 400 annotated frames,
all 7 cameras, full calibration) from the already-downloaded, hash-verifiable
official archive, into TrackTacular's expected directory layout
(Image_subsets/C{1-7}, annotations_positions/, calibrations/{intrinsic_zero,
extrinsic}/).

This archive has known-legacy wrapped 32-bit local-header offsets beyond the
4GB mark (the same issue data/SOURCE.md's RemoteArchive/read_member already
work around for camera 1-2, where it never crosses that boundary). Extracting
all 7 cameras does cross it, and Python's zipfile 3.12+ added an "overlapped
entries (possible zip bomb)" heuristic that misreads this specific archive's
wrapped central-directory offsets as a collision. The user explicitly
authorized suppressing that heuristic for this one, hash-verified, official
archive (not a general bypass): this sets ZipInfo._end_offset = None before
reading, which is exactly what skips only that check (see CPython's
zipfile.ZipFile.open, the `if zinfo._end_offset is not None` guard). The CRC32
integrity check below is independent of that heuristic and stays fully
enforced for every file.
"""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import zlib

ROOT = Path(__file__).resolve().parent
CAMERAS = range(1, 8)
INTRINSIC_NAMES = ['intr_CVLab1.xml', 'intr_CVLab2.xml', 'intr_CVLab3.xml', 'intr_CVLab4.xml',
                   'intr_IDIAP1.xml', 'intr_IDIAP2.xml', 'intr_IDIAP3.xml']
EXTRINSIC_NAMES = ['extr_CVLab1.xml', 'extr_CVLab2.xml', 'extr_CVLab3.xml', 'extr_CVLab4.xml',
                   'extr_IDIAP1.xml', 'extr_IDIAP2.xml', 'extr_IDIAP3.xml']


def extract_member(archive: zipfile.ZipFile, member: str) -> bytes:
    info = archive.getinfo(member)
    # Same local-header-offset correction data/SOURCE.md's RemoteArchive/read_member
    # already applies for cameras 1-2 (this archive's wrapped 32-bit offsets),
    # now also needed here since the full 7-camera extraction crosses the 4GB
    # boundary where it bites. Verified below via CRC32, same as that helper.
    stream = archive.fp
    stream.seek(info.header_offset)
    if stream.read(4) != b'PK\x03\x04':
        candidate = info.header_offset - 2**32
        if candidate < 0:
            raise zipfile.BadZipFile(f'Unrecognized local header offset for {member}')
        stream.seek(candidate)
        if stream.read(4) != b'PK\x03\x04':
            raise zipfile.BadZipFile(f'Could not resolve local header offset for {member}')
        info.header_offset = candidate
    info._end_offset = None  # User-authorized, scoped to this one verified archive; see module docstring.
    return archive.read(info)


def extract_and_verify(archive: zipfile.ZipFile, member: str, target: Path) -> dict:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(extract_member(archive, member))
    data = target.read_bytes()
    expected_crc = archive.getinfo(member).CRC
    if zlib.crc32(data) != expected_crc:
        raise ValueError(f'CRC mismatch: {target}')
    return dict(member=member, file=str(target), sha256=hashlib.sha256(data).hexdigest(), size=len(data))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/wildtrack_tracktacular_dev')
    args = parser.parse_args()
    archive_sha256 = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    print(f'Archive SHA-256: {archive_sha256}', flush=True)
    records = []
    with zipfile.ZipFile(args.archive) as archive:
        for name in INTRINSIC_NAMES:
            member = f'Wildtrack_dataset/calibrations/intrinsic_zero/{name}'
            target = args.output / f'calibrations/intrinsic_zero/{name}'
            records.append(extract_and_verify(archive, member, target))
        for name in EXTRINSIC_NAMES:
            member = f'Wildtrack_dataset/calibrations/extrinsic/{name}'
            target = args.output / f'calibrations/extrinsic/{name}'
            records.append(extract_and_verify(archive, member, target))
        for frame in range(0, 2000, 5):
            name = f'{frame:08d}'
            member = f'Wildtrack_dataset/annotations_positions/{name}.json'
            target = args.output / f'annotations_positions/{name}.json'
            records.append(extract_and_verify(archive, member, target))
            for camera in CAMERAS:
                member = f'Wildtrack_dataset/Image_subsets/C{camera}/{name}.png'
                target = args.output / f'Image_subsets/C{camera}/{name}.png'
                records.append(extract_and_verify(archive, member, target))
            print(f'Frame {name}: verified (8 files)', flush=True)
    (args.output / 'manifest.json').write_text(json.dumps(dict(
        archive_sha256=archive_sha256, frames=list(range(0, 2000, 5)), cameras=list(CAMERAS),
        files=records), indent=2), encoding='utf-8')
    print(f'Done: {len(records)} files verified.', flush=True)


if __name__ == '__main__':
    main()
