"""Generate compose.cameras.yaml: one camera service per video in data/cameras.

The camera ID is the file name minus the extension.
The first camera builds the image. The others reuse it.
"""

import re
import sys
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
VIDEOS_DIR = ROOT / "data" / "cameras"
OUT = ROOT / "compose.cameras.yaml"
SERVICE_TEMPLATE = ROOT / "scripts" / "camera.service.yaml"
BUILD_TEMPLATE = ROOT / "scripts" / "camera.build.yaml"
EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov"}

# Have each camera use the same docker port
# Assign a different host port to each camera 127.0.0.1:FIRST_HOST_PORT + i
FIRST_HOST_PORT = 8001
CAMERA_PORT = 8001


if __name__ == "__main__":
    videos = sorted(p for p in VIDEOS_DIR.glob("*") if p.suffix.lower() in EXTENSIONS)
    if not videos:
        sys.exit(f"No video files with extension in {EXTENSIONS} inside the folder {VIDEOS_DIR}")

    cameras = []
    for i, video in enumerate(videos):

        # Extract camera ID
        camera_id = video.stem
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
                video_name=video.name,
                build=build,
                host_port=FIRST_HOST_PORT + i,
                camera_port=CAMERA_PORT,
            )
        )

    OUT.write_text(
        "services:\n\n"
        + "\n".join(cameras)
    )
    print(f"Generated {len(videos)} cameras in {OUT.name}")
