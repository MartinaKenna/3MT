"""Build a self-contained HTML inspection page; no server or JavaScript."""

import base64
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

from detection.detector import Detection
from detection.evaluation import Evaluation, clip_box
from agents.models import Observation
from demos.visualize import NS, element, label, png_data


STYLE = '''
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#0b1220;color:#e9eef5}
*{box-sizing:border-box}body{margin:0;padding:clamp(16px,3vw,40px)}.wrap{max-width:1800px;margin:auto}
.eyebrow{color:#90a4bf;letter-spacing:.16em;font-size:12px;font-weight:700}h1{font-size:clamp(26px,3vw,42px);margin:10px 0}
p{color:#aabbd0;line-height:1.6;margin:8px 0}.badge{display:inline-block;border:1px solid #2d5360;border-radius:20px;padding:6px 13px;color:#7ee7db;font-size:12px}
header{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap}.meta{font-size:13px;margin:12px 0 22px}
.switch{position:absolute;opacity:0;width:1px;height:1px}.toolbar{display:flex;gap:6px;flex-wrap:wrap;background:#152136;padding:7px;border-radius:14px;width:fit-content;margin:18px 0}
.toolbar label{padding:10px 17px;border-radius:9px;cursor:pointer;color:#afbed0;font-size:14px}
#overlay:checked~.toolbar label[for=overlay],#predictions:checked~.toolbar label[for=predictions],#annotations:checked~.toolbar label[for=annotations],#original:checked~.toolbar label[for=original]{background:#304761;color:white}
.switch:focus-visible~.toolbar{outline:2px solid #7ee7db;outline-offset:3px}
#predictions:checked~main .reference-layer,#annotations:checked~main .prediction-layer,#original:checked~main .reference-layer,#original:checked~main .prediction-layer{display:none}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;color:#b1c1d5;margin:14px 0 22px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}
.cameras{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}.card{min-width:0;background:#152136;border:1px solid #263851;border-radius:18px;overflow:hidden}
.card-head{padding:19px 20px 14px;display:flex;justify-content:space-between;gap:8px;align-items:center}.card-head h2{font-size:18px;margin:0}.card-head span{font-size:12px;color:#94a9c5}
.image{display:block;width:100%;height:auto;background:#0b1220}.stats{display:grid;grid-template-columns:repeat(4,1fr);padding:18px 12px;gap:6px}.stat{text-align:center}.stat strong{display:block;font-size:24px}.stat span{display:block;font-size:11px;color:#aabbd0;margin-top:3px}
.scores{padding:0 20px 18px;font-size:12px;color:#aabbd0}details{border-top:1px solid #263851;padding:15px 20px;font-size:13px}summary{cursor:pointer;color:#c2d3e7}.table-wrap{overflow:auto;max-height:280px}table{border-collapse:collapse;width:100%;font-size:12px;margin-top:12px}td,th{text-align:left;padding:8px;border-bottom:1px solid #263851}.ids{overflow-wrap:anywhere;font-size:12px}
.note{padding:18px 0;font-size:13px;max-width:1100px}code{color:#d6e8ff}.settings{border-top:1px solid #263851;margin-top:16px;padding-top:15px}
@media(max-width:850px){.cameras{grid-template-columns:1fr}.badge{display:none}}
'''


def camera_panel(camera: int, image: Path, predictions: list[Detection], references: list[Observation], evaluation: Evaluation) -> str:
    image_bytes, width, height = png_data(image)
    svg = ET.Element(f'{{{NS}}}svg', {'viewBox': f'0 0 {width} {height}', 'class': 'image', 'role': 'img'})
    element(svg, 'title').text = f'Camera {camera}: YOLO detections and reference annotations'
    element(svg, 'image', width=width, height=height, href='data:image/png;base64,' + base64.b64encode(image_bytes).decode('ascii'))
    layers = [element(svg, 'g', **{'class': 'reference-layer'}), element(svg, 'g', **{'class': 'prediction-layer'})]
    missed = set(evaluation.missed_reference_ids)
    unmatched = set(evaluation.unmatched_detection_ids)
    boxes = [(layers[0], r.bbox, f'GT {r.person_id}', '#ff768f' if r.person_id in missed else '#48e3cb', True)
             for r in references]
    boxes += [(layers[1], p.bbox, f'P{p.detection_id} {p.confidence:.2f}', '#cc9aff' if p.detection_id in unmatched else '#ffc45d', False)
              for p in predictions]
    for layer, box, text, color, reference in boxes:
        x1, y1, x2, y2 = clip_box(box, width, height)
        rectangle = element(layer, 'rect', x=x1, y=y1, width=x2-x1, height=y2-y1, fill='none', stroke=color,
                            stroke_width=3, stroke_dasharray='9 5' if reference else 'none')
        element(rectangle, 'title').text = text
        # Ground-truth labels sit at the top; prediction labels at the bottom.
        x = min(x1, width-150)
        y = max(0, y1-28) if reference else max(0, min(height-28, y2))
        element(layer, 'rect', x=x, y=y, width=150, height=28, fill='#0b1220', fill_opacity='0.9')
        label(layer, x+4, y+21, text, 21, color)
    serialized = ET.tostring(svg, encoding='unicode')
    stats = [(len(predictions), 'YOLO detections'), (len(evaluation.matches), 'Matched'),
             (len(missed), 'Missed GT'), (len(unmatched), 'Unmatched YOLO')]
    stats_html = ''.join(f'<div class="stat"><strong>{n}</strong><span>{title}</span></div>' for n, title in stats)
    percent = lambda value: 'n/a' if value is None else f'{value:.1%}'
    rows = ''.join(f'<tr><td>P{m.detection_id}</td><td>GT {m.reference_id}</td><td>{m.iou:.3f}</td></tr>' for m in evaluation.matches)
    return f'''<section class="card"><div class="card-head"><h2>Camera {camera:02d}</h2><span>{len(references)} annotated people</span></div>
{serialized}<div class="stats">{stats_html}</div>
<div class="scores">Precision {percent(evaluation.precision)} &nbsp; / &nbsp; Recall {percent(evaluation.recall)} &nbsp; / &nbsp; This frame only</div>
<details><summary>Inspect geometric matches and errors</summary>
<p class="ids">Missed reference IDs: {', '.join(map(str, sorted(missed))) or 'None'}</p>
<p class="ids">Unmatched detections: {', '.join('P'+str(x) for x in sorted(unmatched)) or 'None'}</p>
<div class="table-wrap"><table><thead><tr><th>YOLO</th><th>Reference</th><th>IoU</th></tr></thead><tbody>{rows}</tbody></table></div></details></section>'''


def write_report(output: Path, frame: str, panels: list[str], metadata: dict) -> Path:
    params = escape(f"{metadata['model']} | confidence >= {metadata['confidence']} | image size {metadata['image_size']} | device {metadata['device']} | evaluation IoU >= {metadata['evaluation_iou']}")
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WILDTRACK / Detection inspection</title><style>{STYLE}</style></head><body><div class="wrap">
<header><div><div class="eyebrow">3MT / DETECTION LAB</div><h1>Can we find the people?</h1><p>Two synchronized views. Real YOLO predictions, checked against dataset annotations.</p></div><span class="badge">PRETRAINED MODEL / NO TRAINING</span></header>
<p class="meta">Frame {escape(frame)} &nbsp; / &nbsp; {params}</p>
<input class="switch" type="radio" name="view" id="overlay" checked><input class="switch" type="radio" name="view" id="predictions"><input class="switch" type="radio" name="view" id="annotations"><input class="switch" type="radio" name="view" id="original">
<div class="toolbar" role="group" aria-label="Visible layers"><label for="overlay">Overlay</label><label for="predictions">YOLO only</label><label for="annotations">Annotations only</label><label for="original">Original images</label></div>
<div class="legend"><span><i class="dot" style="background:#48e3cb"></i>Matched annotation</span><span><i class="dot" style="background:#ff768f"></i>Missed annotation</span><span><i class="dot" style="background:#ffc45d"></i>Matched YOLO detection</span><span><i class="dot" style="background:#cc9aff"></i>Unmatched YOLO detection</span></div>
<main class="cameras">{''.join(panels)}</main>
<p class="note">Dashed boxes are dataset annotations (GT). Solid boxes are YOLO detections (P), with confidence scores. P IDs are local to each image, not person identities. Geometric matches are for evaluation only; they do not identify a person across cameras.</p>
<details class="settings"><summary>How to interpret this comparison</summary><p>Predictions are processed by descending confidence and matched one-to-one to the remaining annotation with highest intersection-over-union (IoU). Boxes are clipped to the image. The evaluation IoU threshold measures overlap and is separate from YOLO confidence.</p><p>An unmatched detection is not automatically a nonexistent person: occlusion, annotation coverage and box conventions can affect agreement. These two images are a debugging sample, not a benchmark. Switching layers does not change the metrics.</p><p>Rerun with <code>--conf 0.15</code> or <code>--imgsz 1920</code> to inspect another setting. Use <code>--output-dir results/detection_trial</code> to keep runs separate. No tracking or cross-camera recognition is performed.</p></details>
<p class="meta">Images and reference annotations: EPFL WILDTRACK. This page is self-contained and works offline.</p></div></body></html>'''
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding='utf-8')
    return output.resolve()
