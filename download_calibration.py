"""Fetch only two camera calibrations and the original dataset README."""

import hashlib
import json
from pathlib import Path
import zipfile

from download_analysis_sample import ARCHIVE, RemoteArchive, read_member


def main() -> None:
    destination = Path(__file__).resolve().parent / 'data/calibration'
    members = ['README.txt'] + [f'calibrations/{kind}/{prefix}_CVLab{camera}.xml'
        for camera in (1, 2) for kind, prefix in
        [('intrinsic_zero', 'intr'), ('extrinsic', 'extr')]]
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(RemoteArchive()) as archive:
        for member in members:
            content = read_member(archive, 'Wildtrack_dataset/' + member)
            name = Path(member).name
            (destination / name).write_bytes(content)
            records.append(dict(member=member, file=name, sha256=hashlib.sha256(content).hexdigest()))
    (destination / 'manifest.json').write_text(json.dumps(dict(source=ARCHIVE, files=records), indent=2))
    print(f'Saved calibration for cameras 1 and 2 to {destination}')


if __name__ == '__main__':
    main()
