"""Run: python demo.py --cameras 1 2"""

import argparse
import logging
from pathlib import Path

from annotations import load_annotations, visible_people


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore one WILDTRACK frame without ML models.")
    parser.add_argument("--annotations", type=Path, default=Path(__file__).parent / "data" / "00000000.json")
    parser.add_argument("--cameras", type=int, nargs=2, choices=range(1, 8), default=[1, 2])
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()
    if args.cameras[0] == args.cameras[1]:
        parser.error("Choose two different cameras")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        observations = load_annotations(args.annotations)
        groups = [visible_people(observations, c, args.width, args.height) for c in args.cameras]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Frame: {args.annotations.stem}")
    print("GROUND TRUTH: identities supplied by the dataset, not predicted by this program.")
    for camera, people in zip(args.cameras, groups):
        print(f"Camera {camera}: {len(people)} visible people; IDs: {sorted(people)}")
    common = groups[0] & groups[1]
    print(f"Present in both: {len(common)}; ID: {sorted(common)}")


if __name__ == "__main__":
    main()
