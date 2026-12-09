"""Self-contained HTML comparison of baseline NMS vs. DIoU-NMS on crowd-detection images."""

import base64
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2

from visualize import NS, element, label

STYLE = '''
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#0b1220;color:#e9eef5}
*{box-sizing:border-box}body{margin:0;padding:clamp(16px,3vw,40px)}.wrap{max-width:1800px;margin:auto}
.eyebrow{color:#90a4bf;letter-spacing:.16em;font-size:12px;font-weight:700}h1{font-size:clamp(26px,3vw,42px);margin:10px 0}
p{color:#aabbd0;line-height:1.6;margin:8px 0}.badge{display:inline-block;border:1px solid #2d5360;border-radius:20px;padding:6px 13px;color:#7ee7db;font-size:12px}
header{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap}.meta{font-size:13px;margin:12px 0 22px}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;color:#b1c1d5;margin:14px 0 22px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}
.pairs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px;margin-bottom:22px}
.card{min-width:0;background:#152136;border:1px solid #263851;border-radius:18px;overflow:hidden}
.card-head{padding:19px 20px 14px;display:flex;justify-content:space-between;gap:8px;align-items:center}.card-head h2{font-size:18px;margin:0}.card-head span{font-size:12px;color:#94a9c5}
.image{display:block;width:100%;height:auto;background:#0b1220}
.stats{display:grid;grid-template-columns:repeat(3,1fr);padding:18px 12px;gap:6px}.stat{text-align:center}.stat strong{display:block;font-size:24px}.stat span{display:block;font-size:11px;color:#aabbd0;margin-top:3px}
.note{padding:18px 0;font-size:13px;max-width:1100px}code{color:#d6e8ff}
@media(max-width:850px){.pairs{grid-template-columns:1fr}}
'''


def _svg_panel(image_path: Path, boxes: list[tuple[float, float, float, float]], color: str) -> str:
    image_bytes = image_path.read_bytes()
    height, width = cv2.imread(str(image_path)).shape[:2]
    svg = ET.Element(f'{{{NS}}}svg', {'viewBox': f'0 0 {width} {height}', 'class': 'image', 'role': 'img'})
    element(svg, 'image', width=width, height=height, href='data:image/jpeg;base64,' + base64.b64encode(image_bytes).decode('ascii'))
    for x1, y1, x2, y2 in boxes:
        element(svg, 'rect', x=x1, y=y1, width=x2 - x1, height=y2 - y1, fill='none', stroke=color, stroke_width=2)
    return ET.tostring(svg, encoding='unicode')


def image_pair_panel(title: str, image_path: Path, baseline_boxes, diou_boxes, baseline_stats: dict, diou_stats: dict) -> str:
    def stats_html(stats):
        return ''.join(f'<div class="stat"><strong>{stats[k]}</strong><span>{label_}</span></div>'
                        for k, label_ in [('tp', 'Matched'), ('recovered_pairs', 'Close pairs recovered'), ('fp', 'False positives')])
    return f'''<section class="card"><div class="card-head"><h2>{title} -- baseline NMS</h2><span>{len(baseline_boxes)} boxes</span></div>
{_svg_panel(image_path, baseline_boxes, '#ffc45d')}<div class="stats">{stats_html(baseline_stats)}</div></section>
<section class="card"><div class="card-head"><h2>{title} -- DIoU-NMS</h2><span>{len(diou_boxes)} boxes</span></div>
{_svg_panel(image_path, diou_boxes, '#48e3cb')}<div class="stats">{stats_html(diou_stats)}</div></section>'''


def write_report(output: Path, checkpoint_name: str, panels: list[str], totals: dict) -> Path:
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Crowd detection / DIoU-NMS demo</title><style>{STYLE}</style></head><body><div class="wrap">
<header><div><div class="eyebrow">CROWD DETECTION LAB</div><h1>Does DIoU-NMS recover more close pairs?</h1>
<p>CrowdHuman-trained detector, same checkpoint, two suppression methods on the same held-out images.</p></div>
<span class="badge">{checkpoint_name}</span></header>
<div class="legend"><span><i class="dot" style="background:#ffc45d"></i>Baseline NMS (IoU 0.7)</span><span><i class="dot" style="background:#48e3cb"></i>DIoU-NMS (IoU 0.6)</span></div>
<p class="meta">Pooled across the {len(panels)} images shown: baseline recovers {totals['baseline_pairs']} close pairs, DIoU-NMS recovers {totals['diou_pairs']} close pairs
(out of {totals['total_pairs']} GT pairs with IoU&gt;=0.1). These images were picked because the two methods disagree, to make the
mechanism visible -- they are not a random or representative sample. The validated, statistically tested result (bootstrap over
all 800 held-out images, multiple seeds and architectures) is in <code>docs/research_log.md</code>, entries E30/E31/E36-E48.</p>
<main class="pairs">{''.join(panels)}</main>
<p class="note">A "close pair" is two ground-truth people whose boxes overlap (IoU&gt;=0.1); "recovered" means both got their own
matched detection, not merged into one. DIoU-NMS suppresses by IoU minus a penalty for box-center distance, so two
overlapping-but-distinct people survive suppression more often than two duplicate detections of the same person.
Validated on CrowdHuman (<code>docs/research_log.md</code>, entries E14-E48); does NOT transfer to WILDTRACK (E23) and
is only used here, never in <code>detector.py</code>.</p></div></body></html>'''
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding='utf-8')
    return output.resolve()
