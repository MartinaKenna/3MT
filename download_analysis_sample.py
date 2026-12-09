"""Retrieve a fixed temporal sample from the official WILDTRACK archive."""

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile
import zlib

ARCHIVE = 'https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip'
FRAMES = tuple(range(0, 1981, 180))


class RemoteArchive(io.RawIOBase):
    """Bounded HTTP Range access; never downloads the complete archive."""

    def __init__(self) -> None:
        request = urllib.request.Request(ARCHIVE, headers={'Range': 'bytes=0-0'})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise RuntimeError('Server does not support partial downloads')
            self.size = int(response.headers['Content-Range'].split('/')[-1])
        self.position = 0

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        return self.position

    def tell(self) -> int:
        return self.position

    def read(self, size: int = -1) -> bytes:
        size = min(self.size-self.position, size if size >= 0 else self.size-self.position)
        if size <= 0:
            return b''
        if size > 8_000_000:
            raise ValueError('Refusing an unexpectedly large range request')
        start = self.position
        request = urllib.request.Request(ARCHIVE, headers={'Range': f'bytes={start}-{start+size-1}'})
        with urllib.request.urlopen(request, timeout=60) as response:
            expected = f'bytes {start}-{start+size-1}/{self.size}'
            if response.status != 206 or response.headers.get('Content-Range') != expected:
                raise RuntimeError('Server returned an unexpected byte range')
            data = response.read(size + 1)
        if len(data) != size:
            raise RuntimeError('Incomplete range response')
        self.position += size
        return data


def read_member(archive: zipfile.ZipFile, name: str) -> bytes:
    info = copy.copy(archive.getinfo(name))
    # This legacy archive has wrapped 32-bit offsets. Verify the local header
    # before correcting it, and let zipfile verify the member name and CRC.
    stream = archive.fp
    stream.seek(info.header_offset)
    if stream.read(4) != b'PK\x03\x04':
        candidate = info.header_offset - 2**32
        if candidate < 0:
            raise zipfile.BadZipFile('Unrecognized local header offset')
        stream.seek(candidate)
        if stream.read(4) != b'PK\x03\x04':
            raise zipfile.BadZipFile('Could not resolve local header offset')
        info.header_offset = candidate
    return archive.read(info)


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root / 'data/analysis_sample')
    parser.add_argument('--step', type=int, default=180, help='Frame spacing; WILDTRACK annotates every 5 frames (0..1995)')
    args = parser.parse_args()
    frames = tuple(range(0, 1996, args.step)) if args.step != 180 else FRAMES
    records = []
    with zipfile.ZipFile(RemoteArchive()) as archive:
        for frame in frames:
            frame_id = f'{frame:08d}'
            members = [(f'annotations_positions/{frame_id}.json', f'annotations/{frame_id}.json')]
            members += [(f'Image_subsets/C{c}/{frame_id}.png', f'images/C{c}/{frame_id}.png') for c in (1, 2)]
            for member, relative in members:
                path = args.output / relative
                if not path.exists():
                    data = read_member(archive, 'Wildtrack_dataset/' + member)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                data = path.read_bytes()
                if zlib.crc32(data) != archive.getinfo('Wildtrack_dataset/' + member).CRC:
                    raise ValueError(f'Cached file failed archive CRC validation: {path}')
                records.append(dict(member='Wildtrack_dataset/'+member, file=relative,
                                    size=len(data), sha256=hashlib.sha256(data).hexdigest()))
            print(f'Downloaded frame {frame_id}', flush=True)
    (args.output / 'manifest.json').write_text(json.dumps(dict(source=ARCHIVE, frames=list(frames), cameras=[1, 2], files=records), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
