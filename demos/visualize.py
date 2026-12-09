"""Compare two annotated WILDTRACK views using Python standard library only."""

import argparse
import base64
import logging
from pathlib import Path
import struct
import webbrowser
import xml.etree.ElementTree as ET

from annotations import load_annotations, visible_people

NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
COMMON_COLOR = "#40efc1"
SINGLE_COLOR = "#ffce54"


def element(parent: ET.Element, tag: str, **attributes: object) -> ET.Element:
    return ET.SubElement(parent, f"{{{NS}}}{tag}", {k.replace('_', '-'): str(v) for k, v in attributes.items()})


def label(parent: ET.Element, x: float, y: float, text: str, size: int = 18, color: str = "#e9eef5") -> None:
    element(parent, "text", x=x, y=y, fill=color, font_size=size, font_family="Arial, sans-serif").text = text


def png_data(path: Path) -> tuple[bytes, int, int]:
    data = path.read_bytes()
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG image: {path}")
    width, height = struct.unpack(">II", data[16:24])
    if width != 1920 or height != 1080:
        raise ValueError(f"Expected an original 1920x1080 WILDTRACK image: {path}")
    return data, width, height


def create_visualization(annotations: Path, images: Path, output: Path,
                         cameras: tuple[int, int] = (1, 2), person_id: int | None = None) -> Path:
    """Generate a self-contained SVG with embedded images and original coordinates."""
    if len(cameras) != 2 or cameras[0] == cameras[1] or any(c not in range(1, 8) for c in cameras):
        raise ValueError("Choose two different cameras, from 1 to 7")
    observations = load_annotations(annotations)
    loaded = [png_data(images / f"C{c}" / f"{annotations.stem}.png") for c in cameras]
    groups = [visible_people(observations, c) for c in cameras]
    common = groups[0] & groups[1]
    if person_id is not None and person_id not in groups[0] | groups[1]:
        raise ValueError(f"ID {person_id} not visible in the selected cameras")
    svg = ET.Element(f"{{{NS}}}svg", {"viewBox": "0 0 2000 940", "width": "100%", "height": "100%", "preserveAspectRatio": "xMidYMid meet", "style": "display:block;width:100vw;height:100vh;background:#0b1220", "role": "img"})
    element(svg, "title").text = f"WILDTRACK: frame {annotations.stem}, cameras {cameras[0]} and {cameras[1]}"
    element(svg, "desc").text = "Original ground-truth boxes and IDs. Green: present in both views. Amber: present in one view only."
    element(svg, "rect", width=2000, height=940, fill="#0b1220")
    label(svg, 32, 45, "3MT / DATASET EXPLORER", 17, "#94a9c5")
    label(svg, 32, 96, "One moment. Two perspectives.", 40)
    label(svg, 32, 132, f"WILDTRACK  /  Frame {annotations.stem}  /  Synchronized camera views", 20, "#94a9c5")
    element(svg, "rect", x=1650, y=42, width=318, height=58, rx=29, fill="#193b35")
    label(svg, 1680, 79, "GROUND TRUTH", 24, COMMON_COLOR)
    element(svg, "rect", x=32, y=161, width=1936, height=68, rx=16, fill="#152136")
    element(svg, "circle", cx=58, cy=195, r=6, fill=COMMON_COLOR)
    label(svg, 78, 202, f"{len(common)} shared identities", 22)
    element(svg, "circle", cx=430, cy=195, r=6, fill=SINGLE_COLOR)
    label(svg, 450, 202, "Amber: visible in one view only", 22)
    focus = "Showing all annotated people" if person_id is None else f"Focus / Person {person_id}"
    label(svg, 1400, 202, focus, 22, "#94a9c5")
    for index, (camera, image_info, people) in enumerate(zip(cameras, loaded, groups)):
        x = 32 + index * 984
        shown = [o for o in observations if o.camera_id == camera and o.person_id in people
                 and (person_id is None or o.person_id == person_id)]
        element(svg, "rect", x=x, y=253, width=952, height=625, rx=18, fill="#152136", stroke="#283b53")
        label(svg, x+20, 289, f"CAMERA {camera:02d}", 23)
        label(svg, x+500, 289, f"{len(people)} visible  /  {len(shown)} boxes shown", 20, "#94a9c5")
        panel = element(svg, "svg", x=x, y=311, width=952, height=535.5, viewBox="0 0 1920 1080", overflow="hidden")
        image_bytes, width, height = image_info
        element(panel, "image", width=width, height=height,
                href="data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii"))
        for o in shown:
            x1, y1, x2, y2 = o.bbox
            # Clip only the display, preserving the original annotation in the model.
            left, top, right, bottom = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
            color = COMMON_COLOR if o.person_id in common else SINGLE_COLOR
            box = element(panel, "rect", x=left, y=top, width=right-left, height=bottom-top,
                          fill="none", stroke=color, stroke_width=3, data_person=o.person_id)
            element(box, "title").text = f"ID {o.person_id}, camera {camera}, original bounding box {o.bbox}"
        # Labels are drawn last so boxes do not cover the text.
        for o in shown:
            left = min(max(0, o.bbox[0]), width - 94)
            top = min(max(0, o.bbox[1] - 28), height - 28)
            color = COMMON_COLOR if o.person_id in common else SINGLE_COLOR
            element(panel, "rect", x=left, y=top, width=94, height=28, fill="#111b29", fill_opacity="0.9")
            label(panel, left+4, top+21, f"ID {o.person_id}", 22, color)
        label(svg, x+20, 867, "1920 x 1080  /  Original EPFL image", 16, "#94a9c5")
    label(svg, 32, 918, "Same ID = same annotated person. These are dataset labels, not model predictions.", 20, "#94a9c5")
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(svg).write(output, encoding="utf-8", xml_declaration=True)
    return output.resolve()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=root / "data" / "00000000.json")
    parser.add_argument("--images", type=Path, default=root / "data" / "images")
    parser.add_argument("--cameras", nargs=2, type=int, default=[1, 2], choices=range(1, 8))
    parser.add_argument("--person", type=int, help="Show only this annotated person ID")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-open", action="store_true", help="Generate the file without opening the browser")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    suffix = "all" if args.person is None else f"person_{args.person}"
    output = args.output or root / "results" / f"{args.annotations.stem}_C{args.cameras[0]}_C{args.cameras[1]}_{suffix}.svg"
    try:
        result = create_visualization(args.annotations, args.images, output, tuple(args.cameras), args.person)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Visualization saved: {result}")
    if not args.no_open and not webbrowser.open(result.as_uri()):
        print("Open the SVG file in your browser manually.")


if __name__ == "__main__":
    main()
