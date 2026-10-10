"""Locked NMS comparison: development calibration, disjoint evaluation, measured timing.

Custom clipped-box diagnostics, NOT the official CrowdHuman evaluator.
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import zipfile

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.yolo'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import nms
from crowd_detection.crowd_training import CrowdDataset, collate
from crowd_detection.nms_sweep import load_model, diou_nms
from crowd_detection.evaluate_crowd_pilot import summarize, score_image

OUT = ROOT / 'results/nms_audit'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_unseen():
    """Use the next 400 hash-ordered official-val IDs, excluding every saved run ID."""
    dest = ROOT / 'data/crowd_pilot'
    seen = set()
    for path in (ROOT / 'results/crowd_training').glob('*/predictions.json'):
        seen.update(row['id'] for row in json.loads(path.read_text()))
    seen.update(row['ID'] for row in json.loads((dest / 'val.json').read_text()))
    labels = {r['ID']: r for r in map(json.loads, (dest / 'annotation_val.odgt').read_text().splitlines())}
    with zipfile.ZipFile(dest / 'CrowdHuman_val.zip') as archive:
        available = {Path(n).stem: n for n in archive.namelist() if n.lower().endswith('.jpg')}
        chosen = sorted(labels.keys() & available.keys() - seen,
                        key=lambda s: hashlib.sha256(('pilot-v1:' + s).encode()).hexdigest())[:400]
        assert len(chosen) == 400 and not set(chosen) & seen
        rows = []
        for identity in chosen:
            data = archive.read(available[identity])
            path = dest / 'images/audit_unseen' / (identity + '.jpg')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            rows.append(dict(**labels[identity], image=str(path.relative_to(dest)), sha256=hashlib.sha256(data).hexdigest()))
    (dest / 'audit_unseen.json').write_text(json.dumps(rows))
    return chosen


@torch.no_grad()
def infer(model, split):
    rows, forward_ms = [], []
    loader = DataLoader(CrowdDataset(split), batch_size=4, collate_fn=collate, num_workers=0)
    for batch in loader:
        images = batch['img'].cuda()
        torch.cuda.synchronize(); start = time.perf_counter()
        raw = model(images)[0]
        torch.cuda.synchronize(); forward_ms.append((time.perf_counter() - start) * 1000 / len(images))
        for j, item in enumerate(batch['items']):
            a = raw[j].cpu().numpy(); keep = a[4] >= .05
            x, y, w, h = a[:4, keep]
            boxes = np.stack([x-w/2, y-h/2, x+w/2, y+h/2], axis=1)
            rows.append(dict(id=item['id'], boxes=boxes, scores=a[4, keep],
                             full=item['full'].tolist(), visible=item['visible'].tolist(),
                             ignore=item['ignore'].tolist(), image_size=640))
    return rows, forward_ms


def suppress(rows, method):
    result, durations = [], []
    for row in rows:
        boxes, scores = row['boxes'], row['scores']
        start = time.perf_counter()
        if method == 'baseline':
            ids = nms(torch.from_numpy(boxes), torch.from_numpy(scores), .7).numpy()[:300]
            b, s = boxes[ids], scores[ids]
        else:
            b, s = diou_nms(boxes, scores, .6, beta=1., max_det=300)
        durations.append((time.perf_counter()-start)*1000)
        result.append({**{k:v for k,v in row.items() if k not in ('boxes','scores')},
                       'predictions':[list(map(float,bx))+[float(sc),0] for bx,sc in zip(b,s)]})
    return result, durations


def calibrate(rows):
    # Threshold rule uses precision alone, never pair recall. Save the complete grid.
    curve = []
    for threshold in np.arange(.05, .951, .01):
        items = [score_image(r, float(threshold)) for r in rows]
        tp = sum(r['tp'] for r in items); fp = sum(r['fp'] for r in items)
        curve.append(dict(threshold=float(threshold), precision=tp/max(1,tp+fp)))
    chosen = min(curve, key=lambda r:(abs(r['precision']-.70), r['threshold']))
    return chosen, curve


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'report.json').exists():
        raise FileExistsError('Completed audit exists; preserve it rather than overwriting.')
    checkpoint = ROOT / 'results/crowd_training/baseline_large_seed17/last.pt'
    protocol = dict(checkpoint_sha256=digest(checkpoint), source_sha256=digest(Path(__file__)),
        development_sha256=digest(ROOT/'data/crowd_pilot/val.json'),
        nms=dict(baseline_iou=.7, diou_iou=.6, distance_weight=1., candidate_floor=.05, max_det=300),
        selection='Closest development precision to .70 on confidence grid .05:.01:.95; freeze before unseen evaluation',
        timing='FP32 GPU forward batch 4 excluding I/O; CPU NMS same person-only candidates; three passes, first excluded',
        metrics='Custom clipped-box IoU .5, pair GT IoU .1, confidence-floor .05 AP50; not official CrowdHuman AP/MR/JI')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    model = load_model(checkpoint)
    with torch.no_grad():
        for _ in range(5): model(torch.zeros(4,3,640,640,device='cuda'))
    print('Development inference',flush=True)
    raw, forward = infer(model,'val')
    report = dict(protocol=protocol,hardware=dict(gpu=torch.cuda.get_device_name(),
        gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__,
        cpu=os.environ.get('PROCESSOR_IDENTIFIER',platform.processor()),platform=platform.platform(),
        cpu_threads=torch.get_num_threads()), development={}, unseen={})
    thresholds = {}
    for method in ('baseline','diou'):
        rows,_ = suppress(raw,method)
        chosen,curve = calibrate(rows); thresholds[method]=chosen['threshold']
        stats,items = summarize(rows,thresholds[method])
        report['development'][method]=dict(threshold=thresholds[method],metrics=stats)
        (OUT/f'development_{method}.json').write_text(json.dumps(dict(curve=curve,images=items,predictions=rows)))
        print(method,chosen,stats['pair_recall'],flush=True)
    (OUT/'frozen_thresholds.json').write_text(json.dumps(thresholds,indent=2))
    ids = prepare_unseen()
    (OUT/'unseen_ids.json').write_text(json.dumps(ids))
    print('Unseen inference: thresholds frozen',flush=True)
    raw, unseen_forward = infer(model,'audit_unseen')
    details={}
    for method in ('baseline','diou'):
        times=[]
        for repeat in range(3):
            rows,durations=suppress(raw,method)
            if repeat: times.extend(durations)
        stats,items=summarize(rows,thresholds[method]); details[method]=items
        report['unseen'][method]=dict(threshold=thresholds[method],metrics=stats,
            nms_ms_mean=float(np.mean(times)),nms_ms_p50=float(np.median(times)),nms_ms_p95=float(np.percentile(times,95)))
        (OUT/f'unseen_{method}.json').write_text(json.dumps(dict(images=items,predictions=rows,timing_ms=times)))
    delta=np.array([b['recovered_pairs']-a['recovered_pairs'] for a,b in zip(details['baseline'],details['diou'])])
    denom=np.array([a['pairs'] for a in details['baseline']])
    rng=np.random.default_rng(41); draws=[]
    for _ in range(5000):
        ix=rng.integers(0,len(delta),len(delta)); draws.append(float(delta[ix].sum()/max(1,denom[ix].sum())))
    report['unseen_pair_difference']=dict(value=float(delta.sum()/denom.sum()),ci95=np.percentile(draws,[2.5,97.5]).tolist(),
        note='Paired image bootstrap at frozen thresholds; not necessarily equal unseen precision; source correlation unmodeled')
    report['gpu_forward_ms_mean']=float(np.mean(unseen_forward))
    report['gpu_peak_allocated_mb']=torch.cuda.max_memory_allocated()/1024**2
    (OUT/'bootstrap.json').write_text(json.dumps(draws))
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
