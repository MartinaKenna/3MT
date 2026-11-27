"""Generate compose.cameras.yaml: one camera service per camera directory of a dataset.

The camera ID is the name of the camera directory.
The tuple center stores the ID and URL of every camera.
The first camera builds the image. The others reuse it.
"""

import re
import sys
from argparse import ArgumentParser
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "compose.cameras.yaml"
SERVICE_TEMPLATE = ROOT / "scripts" / "camera.service.yaml"
BUILD_TEMPLATE = ROOT / "scripts" / "camera.build.yaml"

# Have each camera use the same docker port
# Assign a different host port to each camera 127.0.0.1:FIRST_HOST_PORT + i
FIRST_HOST_PORT = 18001
CAMERA_PORT = 8001


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("dataset_dir", type=Path, help="folder with one camera directory per camera")
    return parser.parse_args()


if __name__ == "__main__":
    dataset_dir = parse_args().dataset_dir.resolve()
    camera_dirs = sorted(p.parent for p in dataset_dir.glob("*/camera.json"))
    if not camera_dirs:
        sys.exit(f"No camera directories (with a camera.json) inside {dataset_dir}")

    cameras = []
    for i, camera_dir in enumerate(camera_dirs):

        # Extract camera ID
        camera_id = camera_dir.name
        if not re.fullmatch(r"[A-Za-z0-9_-]+", camera_id):
            sys.exit(f"Camera IDs can only use letters, digits, - and _. Invalid camera id: {camera_id}.")

        # Only the first camera builds the image
        if i == 0:
            build = BUILD_TEMPLATE.read_text()
        else:
            build = ""

        # Fill in service template with camera details
        cameras.append(
            Template(SERVICE_TEMPLATE.read_text()).substitute(
                camera_id=camera_id,
                dataset_dir=dataset_dir,
                build=build,
                host_port=FIRST_HOST_PORT + i,
                camera_port=CAMERA_PORT,
            )
        )

    camera_urls = ",".join(f"{c.name}=http://camera-{c.name}:{CAMERA_PORT}" for c in camera_dirs)
    tuple_center = f'  tuple-center:\n    environment:\n      CAMERAS: "{camera_urls}"\n'

    OUT.write_text(
        "services:\n\n"
        + tuple_center + "\n"
        + "\n".join(cameras)
    )
    print(f"Generated {len(camera_dirs)} cameras in {OUT.name}")
