"""Offline SVG camera overlays and metric ground map, with simple layer controls."""

import base64
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

from detection.evaluation import clip_box
from geometry import inside_grid
from visualize import NS, element, label, png_data

COLORS = {1: '#55d8ff', 2: '#ffb75c'}
GT = '#8eefb1'


def marker(parent: ET.Element, x: float, y: float, color: str, title: str,
           radius: float = 7, cross: bool = False) -> None:
    group = element(parent, 'g')
    element(group, 'title').text = title
    if cross:
        element(group, 'path', d=f'M{x-radius},{y}h{radius*2} M{x},{y-radius}v{radius*2}',
                stroke=color, stroke_width=radius / 2, fill='none')
    else:
        element(group, 'circle', cx=x, cy=y, r=radius, fill=color, stroke='#0b1220', stroke_width=radius / 4)


def camera_svg(camera: dict, image: Path) -> str:
    content, width, height = png_data(image)
    svg = ET.Element(f'{{{NS}}}svg', {'viewBox': f'0 0 {width} {height}', 'role': 'img'})
    element(svg, 'title').text = f"Camera {camera['camera']} ground-plane diagnostics"
    element(svg, 'image', width=width, height=height,
            href='data:image/png;base64,' + base64.b64encode(content).decode('ascii'))
    gt = element(svg, 'g', **{'class': 'gt-layer'})
    for r in camera['references']:
        if r['projected_pixel'] is not None:
            x, y = r['projected_pixel']
            if 0 <= x < width and 0 <= y < height:
                marker(gt, x, y, GT, f"GT {r['reference_id']}: projected annotated ground position", 12, True)
                label(gt, x + 14, y - 10, f"G{r['reference_id']}", 19, GT)
    predicted = element(svg, 'g', **{'class': 'yolo-layer'})
    for r in camera['detections']:
        x1, y1, x2, y2 = clip_box(r['bbox'], width, height)
        color = COLORS[camera['camera']] if r['ground'] is not None else '#ff788a'
        box = element(predicted, 'rect', x=x1, y=y1, width=x2-x1, height=y2-y1,
                      fill='none', stroke=color, stroke_width=2, **{'class': 'box-layer'})
        element(box, 'title').text = f"P{r['detection_id']} / {r['confidence']:.2f} / {r['status']}"
        x, y = r['pixel']
        marker(predicted, x, min(y, height-7), color, f"P{r['detection_id']}: {r['status']}", 9)
        label(predicted, min(x+12, width-85), min(y-12, height-20), f"P{r['detection_id']}", 20, color)
    return ET.tostring(svg, encoding='unicode')


def map_svg(frame: dict) -> str:
    # Equal scale on both axes: 16 SVG units per meter.
    svg = ET.Element(f'{{{NS}}}svg', {'viewBox': '0 0 254 630', 'role': 'img', 'class': 'map'})
    element(svg, 'title').text = 'Ground plane in meters; north is not specified'
    def xy(p):
        return 40 + (p[0] + 3)*16, 600 - (p[1] + 9)*16
    for x in range(-3, 10, 3):
        a, b = xy((x, -9)), xy((x, 27))
        element(svg, 'line', x1=a[0], y1=a[1], x2=b[0], y2=b[1], stroke='#2c3b50')
        label(svg, a[0]-6, 617, str(x), 10, '#9dacbf')
    for y in range(-9, 28, 3):
        a, b = xy((-3, y)), xy((9, y))
        element(svg, 'line', x1=a[0], y1=a[1], x2=b[0], y2=b[1], stroke='#2c3b50')
        label(svg, 12, a[1]+3, str(y), 10, '#9dacbf')
    label(svg, 105, 629, 'X (m)', 10, '#9dacbf')
    label(svg, 8, 13, 'Y (m)', 10, '#9dacbf')
    gt = element(svg, 'g', **{'class': 'gt-layer'})
    visible = {r['reference_id'] for c in frame['cameras'] for r in c['references']}
    for identity, world in frame['reference_positions'].items():
        if identity in visible:
            marker(gt, *xy(world), GT, f'GT {identity}: X={world[0]:.2f}, Y={world[1]:.2f} m', 4, True)
    predicted = element(svg, 'g', **{'class': 'yolo-layer'})
    for camera in frame['cameras']:
        for r in camera['detections']:
            if r['ground'] is not None and inside_grid(r['ground']):
                marker(predicted, *xy(r['ground']), COLORS[camera['camera']],
                    f"C{camera['camera']} P{r['detection_id']}: X={r['ground'][0]:.2f}, Y={r['ground'][1]:.2f} m", 3.5)
    return ET.tostring(svg, encoding='unicode')


STYLE = '''
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#0b1220;color:#edf3fc}
*{box-sizing:border-box}body{margin:0;padding:20px 28px}.wrap{max-width:1440px;margin:auto}
h1{font-size:clamp(24px,3vw,36px);margin:6px 0}h2{font-size:16px;margin:0}p{color:#a8bad1;line-height:1.5;font-size:13px;margin:8px 0}
.eyebrow{color:#8eefb1;letter-spacing:.16em;font-size:11px}nav{display:flex;gap:6px;flex-wrap:wrap;margin:14px 0}a{color:#b4c9e8;text-decoration:none;padding:5px 9px;background:#17243a;border-radius:6px;font-size:12px}a.active{background:#315b68;color:white}
.controls{display:flex;gap:18px;flex-wrap:wrap;margin:12px 0;font-size:13px;color:#b4c9e8}.layout{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:16px;align-items:start}.cameras{display:grid;gap:12px;min-width:0}.card{background:#142035;border:1px solid #293a52;border-radius:12px;overflow:hidden}.head{padding:10px 14px;display:flex;justify-content:space-between;gap:12px;font-size:12px;color:#a8bad1}.camera svg{display:block;width:100%;max-height:31vh}.map{display:block;width:100%;height:min(67vh,700px)}.legend{padding:0 14px 12px;font-size:12px;line-height:1.8;color:#a8bad1}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:14px 0}.metric{background:#142035;padding:13px;border-radius:10px;font-size:12px;color:#a8bad1}.metric strong{display:block;font-size:22px;color:#edf3fc;margin-bottom:4px}.note{max-width:1050px}details{background:#142035;padding:14px;border-radius:10px;margin:12px 0}summary{cursor:pointer;font-size:14px}.table{overflow:auto;max-height:280px}table{width:100%;border-collapse:collapse;font-size:12px}td,th{text-align:left;padding:8px;border-bottom:1px solid #293a52}.hide-gt .gt-layer,.hide-yolo .yolo-layer,.hide-boxes .box-layer{display:none}
@media(max-width:850px){body{padding:14px}.layout{grid-template-columns:1fr}.camera svg{max-height:none}.map{height:65vh}.stats{grid-template-columns:1fr}.head{flex-wrap:wrap}}
'''


def write_page(path: Path, frame: dict, sample: Path, frames: list[int], summary: dict, metadata: dict) -> None:
    navigation = ''.join(f'<a class="{"active" if f == frame["frame"] else ""}" href="{f:08d}.html">{f/10:g}s</a>' for f in frames)
    panels = []
    rows = []
    for camera in frame['cameras']:
        detections = camera['detections']
        excluded = sum(r['ground'] is None for r in detections)
        outside = sum(r['status'] == 'outside-grid' for r in detections)
        panels.append(f'<section class="card camera"><div class="head"><h2>Camera {camera["camera"]:02d}</h2><span>{len(detections)} detections / {excluded} withheld / {outside} outside map</span></div>'
            + camera_svg(camera, sample / f'images/C{camera["camera"]}/{frame["frame"]:08d}.png') + '</section>')
        for r in detections:
            ground = '—' if r['ground'] is None else f"{r['ground'][0]:.2f}, {r['ground'][1]:.2f}"
            ref = '—' if r['evaluation_reference_id'] is None else str(r['evaluation_reference_id'])
            error = '—' if r['error_m'] is None else f"{r['error_m']:.2f}"
            rows.append(f'<tr><td>C{camera["camera"]} P{r["detection_id"]}</td><td>{ground}</td><td>{r["status"]}</td><td>{ref}</td><td>{error}</td></tr>')
    metrics = []
    for key, title in [('gt_box_foot_error_m', 'GT box bottom-center → annotated position'),
                       ('matched_yolo_foot_error_m', 'IoU-matched YOLO → annotated position'),
                       ('paired_camera_distance_m', 'C1 ↔ C2 / GT-paired detections')]:
        metric = summary[key]
        value = 'n/a' if metric['median'] is None else f"{metric['median']:.2f} m"
        tail = 'n/a' if metric['p90'] is None else f"{metric['p90']:.2f} m"
        metrics.append(f'<div class="metric"><strong>{value}</strong>{title}<br>Median · p90 {tail} · n={metric["count"]}</div>')
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WILDTRACK / Ground-plane lab</title><style>{STYLE}</style></head>
<body><div class="wrap"><div class="eyebrow">3MT / GEOMETRY LAB</div><h1>Two views. One ground plane.</h1>
<p>Frame {frame['frame']:08d} · {frame['frame']/10:g} seconds · cached {escape(metadata['detection_config']['model'])} · confidence ≥ {metadata['confidence']} · no identity inference</p>
<nav aria-label="Sample frames">{navigation}</nav>
<div class="controls"><label><input type="checkbox" checked data-layer="gt"> Annotated ground points (green +)</label><label><input type="checkbox" checked data-layer="yolo"> YOLO foot estimates (dots)</label><label><input type="checkbox" checked data-layer="boxes"> YOLO boxes</label></div>
<main class="layout"><div class="cameras">{''.join(panels)}</div><aside class="card"><div class="head"><h2>Ground plane / meters</h2></div>{map_svg(frame)}<div class="legend"><span style="color:{GT}">+ Annotated position</span><br><span style="color:{COLORS[1]}">● Camera 1 estimate</span> · <span style="color:{COLORS[2]}">● Camera 2 estimate</span><br>Red image dots: withheld estimates.<br>Hover map points for camera / local ID.<br>Outside-grid estimates are listed below.</div></aside></main>
<p class="note">Green crosses in images are calibrated projections of annotated ground positions. Colored dots use the bottom-center of each YOLO box as an approximate footpoint. Nearby dots are candidates, not proof of a shared identity. P numbers are local to each camera and frame.</p>
<h2>Diagnostic statistics / all {summary['frames']} generated instants</h2><div class="stats">{''.join(metrics)}</div>
<p class="note">Errors use only finite, non-border projections. YOLO error and cross-camera distance are conditional on evaluation box matches at IoU ≥ {metadata['evaluation_iou']}; hard misses are excluded, so these values do not measure complete matching accuracy. Repeated people and correlated frames are not independent samples.</p>
<details><summary>Inspect this frame's estimates and evaluation-only labels</summary><div class="table"><table><thead><tr><th>Local detection</th><th>X, Y (m)</th><th>Projection status</th><th>IoU reference ID</th><th>Error (m)</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></details>
<details><summary>Assumptions and calibration checks</summary><p>The dataset README specifies a 480 × 1440 grid, spacing 0.025 m, origin (−3, −9) m. Calibration translations are converted from centimeters to meters. Provided images are undistorted: intrinsic_zero is required. The ground is treated as Z=0; this is a plane projection, not stereo triangulation.</p><p>Boxes within {metadata['border_margin_px']} px of either side or the bottom edge are withheld. Feet can still be hidden inside non-border boxes. Ground-plane assumptions fail on stairs or other elevated surfaces. Points outside the annotated grid are retained in JSON and the table, but omitted from the fixed-extent map.</p><p>Projecting an annotated position into a camera and back checks algebra, not physical calibration accuracy. Compare green crosses to actual feet visually. The GT box-bottom discrepancy also includes the dataset's rectangle convention; it is not a pure calibration error. Cross-camera diagnostic pairs use existing GT labels only for evaluation.</p><p>Experimental addition to the report architecture. No training, tracking, agent identity updates or global matching. Predictions remain unchanged.</p></details>
<p>Offline report · <a href="projection.json">Machine-readable results</a></p></div>
<script>document.querySelectorAll('[data-layer]').forEach(input=>input.addEventListener('change',()=>document.body.classList.toggle('hide-'+input.dataset.layer,!input.checked)));</script></body></html>'''
    path.write_text(html, encoding='utf-8')
