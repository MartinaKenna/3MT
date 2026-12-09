"""Offline comparison of box-bottom and ankle estimates, without model inference."""

import base64
from pathlib import Path
import xml.etree.ElementTree as ET

from views.geometry_view import STYLE, COLORS, GT, map_svg, marker
from visualize import NS, element, label, png_data

NAMES = dict(detector_box='Original detector / box bottom', pose_box='Pose model / box bottom',
             pose_ankles='Pose model / ankle midpoint')


def camera_svg(camera: dict, image: Path, ankle_mode: bool) -> str:
    content, width, height = png_data(image)
    svg = ET.Element(f'{{{NS}}}svg', {'viewBox': f'0 0 {width} {height}', 'role': 'img'})
    element(svg, 'image', width=width, height=height, href='data:image/png;base64,'+base64.b64encode(content).decode())
    for r in camera['references']:
        if r['projected_pixel']:
            marker(svg, *r['projected_pixel'], GT, f"GT {r['reference_id']}", 10, True)
    for d in camera['detections']:
        x1,y1,x2,y2=d['bbox']
        color=COLORS[camera['camera']] if d['ground'] is not None else '#ff788a'
        element(svg,'rect',x=x1,y=y1,width=x2-x1,height=y2-y1,fill='none',stroke=color,stroke_width=2)
        label(svg,x1,max(20,y1-7),f"P{d['detection_id']}",20,color)
        if d['ground'] is not None:
            marker(svg,*d['pixel'],color,f"P{d['detection_id']}: {d['status']}",10)
            if ankle_mode:
                for ankle in d['ankles']:
                    marker(svg,*ankle[:2],'#ffffff',f'Ankle confidence {ankle[2]:.2f}',6)
                element(svg,'line',x1=(x1+x2)/2,y1=y2,x2=d['pixel'][0],y2=d['pixel'][1],stroke='#ffffff',stroke_width=2)
    return ET.tostring(svg,encoding='unicode')


def write_comparison(output: Path, methods: dict, summary: dict, paired: dict,
                     sample: Path, metadata: dict) -> None:
    def metric(value):
        return 'n/a' if value is None else f'{value:.3f}'
    rows=[]
    for name,s in summary.items():
        raw=s['matched_yolo_foot_error_m'];common=s['common_reference_error_m'];audit=s['nearest_within_1m']
        rows.append(f'<tr><td>{NAMES[name]}</td><td>{s["detections"]}</td><td>{raw["count"]}</td><td>{metric(raw["median"])}</td><td>{metric(common["median"])}</td><td>{audit["correct"]} / {audit["wrong"]} / {audit["unknown"]}</td></tr>')
    stats=f'''<details open><summary>All 12 instants / diagnostic comparison</summary><div class="table"><table><thead><tr><th>Method</th><th>Boxes</th><th>Evaluable points</th><th>Median error (m)</th><th>Shared cohort error (m)</th><th>Nearest ≤1m: correct / wrong / unknown</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>Shared cohort: {summary['pose_box']['common_reference_error_m']['count']} reference observations evaluable by all three methods. Same-pose paired comparison: {paired['count']} observations; median box error {metric(paired['box']['median'])} m versus ankles {metric(paired['ankles']['median'])} m; ankles improve {paired['improved']} individual observations.</p>
<p>The nearest-neighbor audit uses all finite estimates, including outside-grid points. It is directed C1→C2, not one-to-one. Different coverage changes the number of opportunities for errors. Unknown labels are not automatically false matches. Evaluation IDs come from IoU ≥0.5 box matches and can themselves be imperfect.</p></details>'''
    controlled = paired['same_candidates_nearest_within_1m']
    stats += '<p>Controlled nearest-neighbor audit using identical pose detections in both methods: ' + '; '.join(f"{name}: {value['correct']} correct, {value['wrong']} wrong, {value['unknown']} unknown, {value['abstained']} abstained" for name,value in controlled.items()) + '.</p>'
    for method,frames in methods.items():
        for frame in frames:
            number=frame['frame']
            nav=''.join(f'<a href="{name}_{number:08d}.html" class="{"active" if name==method else ""}">{title}</a>' for name,title in NAMES.items())
            times=''.join(f'<a href="{method}_{f["frame"]:08d}.html">{f["frame"]/10:g}s</a>' for f in frames)
            panels=''.join(f'<section class="card camera"><div class="head"><h2>Camera {c["camera"]}</h2><span>{sum(d["ground"] is not None for d in c["detections"])} / {len(c["detections"])} usable estimates</span></div>'+camera_svg(c,sample/f'images/C{c["camera"]}/{number:08d}.png',method=='pose_ankles')+'</section>' for c in frame['cameras'])
            html=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WILDTRACK / Pose comparison</title><style>{STYLE}</style></head><body><div class="wrap"><div class="eyebrow">3MT / FOOTPOINT EXPERIMENT</div><h1>Do ankles improve localization?</h1><p>Pretrained YOLO26 nano · 1280px · detection confidence 0.25 · frame {number:08d} · no training</p><nav>{nav}</nav><nav>{times}</nav><main class="layout"><div class="cameras">{panels}</div><aside class="card"><div class="head"><h2>Ground plane / meters</h2></div>{map_svg(frame)}<div class="legend">Green +: annotated position<br>Cyan: C1 estimate · Orange: C2 estimate<br>Hover map points for local IDs.<br>Outside-grid points omitted from map.</div></aside></main><p>Red boxes: estimate withheld. Green crosses: projected annotated positions. In ankle mode, white dots show both ankles, colored dots their midpoint, and white lines the shift from the box bottom. P IDs differ between models and never imply cross-camera identity.</p>{stats}<details><summary>Assumptions and reproducibility</summary><p>Both ankle confidences must be ≥{metadata['ankle_confidence']}; this is not proof that the ankles are visible or correct. Border boxes and ankle points are excluded. No single-ankle fallback. The ankle midpoint is above actual ground contact and may introduce bias. Ground-plane Z=0 and existing calibration are unchanged.</p><p>Box and ankle estimates from the pose model share identical detections and evaluation labels. Shared-cohort errors control for differing detector coverage, but exclude difficult misses. This development sample is not an independent benchmark. No model or threshold was trained on it.</p><p>Run: .\\.venv\\Scripts\\python.exe pose_experiment.py<br>Full results: <a href="comparison.json">comparison.json</a></p></details></div></body></html>'''
            (output/f'{method}_{number:08d}.html').write_text(html,encoding='utf-8')
    (output/'index.html').write_bytes((output/f'pose_ankles_{methods["pose_ankles"][0]["frame"]:08d}.html').read_bytes())
