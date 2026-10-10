"""Development diagnostics with ignore handling; not the official CrowdHuman evaluator."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent


def overlaps(a,b,ioa=False):
    a=np.asarray(a,dtype=float).reshape(-1,4);b=np.asarray(b,dtype=float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(-1)
    area=np.maximum(0,a[:,2:]-a[:,:2]).prod(-1)[:,None]
    denom=area if ioa else area+np.maximum(0,b[:,2:]-b[:,:2]).prod(-1)[None,:]-inter
    return inter/np.maximum(denom,1e-9)


def score_image(row,confidence=.25):
    size=row.get('image_size',640)
    predictions=sorted([np.clip(p[:4],0,size).tolist()+p[4:] for p in row['predictions'] if p[4]>=confidence],key=lambda p:-p[4])
    full=row['full'];used=set();outcomes=[];matched=[];duplicates=0;ignored=0
    matrix=overlaps([p[:4] for p in predictions],full)
    ignore=overlaps([p[:4] for p in predictions],row['ignore'],True)
    for i,p in enumerate(predictions):
        candidates=[j for j in range(len(full)) if j not in used and matrix[i,j]>=.5]
        if candidates:
            j=max(candidates,key=lambda j:matrix[i,j]);used.add(j);matched.append((i,j));outcomes.append((p[4],1))
        elif ignore.shape[1] and ignore[i].max()>.5:
            ignored+=1
        else:
            outcomes.append((p[4],0));duplicates+=int(bool(used) and any(matrix[i,j]>=.5 for j in used))
    crowd=overlaps(full,full);pairs=[(i,j) for i in range(len(full)) for j in range(i+1,len(full)) if crowd[i,j]>=.1]
    return dict(id=row['id'],gt=len(full),tp=len(used),fp=len(outcomes)-len(used),fn=len(full)-len(used),
                ignored=ignored,duplicates=duplicates,pairs=len(pairs),recovered_pairs=sum(i in used and j in used for i,j in pairs),outcomes=outcomes)


def summarize(rows,confidence=.25):
    images=[score_image(r,confidence) for r in rows]
    total={k:sum(r[k] for r in images) for k in ['gt','tp','fp','fn','ignored','duplicates','pairs','recovered_pairs']}
    total['precision']=total['tp']/max(1,total['tp']+total['fp']);total['recall']=total['tp']/max(1,total['gt'])
    total['pair_recall']=total['recovered_pairs']/max(1,total['pairs'])
    ranked=sorted([o for r in rows for o in score_image(r,.05)['outcomes']],key=lambda o:-o[0])
    tp=np.cumsum([p[1] for p in ranked]);precision=tp/np.arange(1,len(tp)+1);recall=tp/max(1,total['gt'])
    total['ap50_101pt_conf_floor_005']=float(np.mean([precision[recall>=t].max() if np.any(recall>=t) else 0 for t in np.linspace(0,1,101)]))
    fp=np.cumsum([1-p[1] for p in ranked])
    total['recall_at_fppi']={str(budget):float(recall[fp<=budget*len(rows)].max()) if np.any(fp<=budget*len(rows)) else 0. for budget in (.1,1,2,4,8)}
    return total,images


def same_evaluation_cohort(images, baseline):
    """Never pair different image sets or different GT denominators."""
    return [(r['id'],r['gt'],r['pairs']) for r in images] == [(r['id'],r['gt'],r['pairs']) for r in baseline]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--baseline',default='baseline_large_seed17',help='Explicit baseline; only identical ordered image IDs are paired')
    args=parser.parse_args()
    out=ROOT/'results/crowd_training';results={};details={}
    for path in sorted(out.glob('*/predictions.json')):
        config=json.loads((path.parent/'config.json').read_text())
        if not config.get('complete'):continue
        rows=json.loads(path.read_text());name=path.parent.name
        results[name],details[name]=summarize(rows)
        results[name]['images']=len(rows)
    # Paired image bootstrap for exploratory recall differences, seed fixed.
    bootstrap={}
    for name,images in details.items():
        base=details.get(args.baseline)
        if not base or name==args.baseline:continue
        if not same_evaluation_cohort(images,base):continue
        delta=np.array([r['tp']-b['tp'] for r,b in zip(images,base)]);gt=np.array([r['gt'] for r in images])
        rng=np.random.default_rng(41);draws=[]
        for _ in range(2000):
            ix=rng.integers(0,len(images),len(images));draws.append(delta[ix].sum()/max(1,gt[ix].sum()))
        bootstrap[name]=dict(baseline=args.baseline,recall_difference=float(delta.sum()/gt.sum()),image_bootstrap_95=list(map(float,np.percentile(draws,[2.5,97.5]))))
    report=dict(protocol='Pilot diagnostics: confidence .25, IoU .5 one-to-one greedy; unmatched predictions ignored at prediction-area overlap >.5 with ignore regions; AP50 uses confidence floor .05; not official MR/JI',results=results,paired_recall=bootstrap)
    (out/'comparison.json').write_text(json.dumps(report,indent=2))
    table=''.join(f'<tr><td>{name}</td><td>{r["tp"]}</td><td>{r["fp"]}</td><td>{r["fn"]}</td><td>{r["recall"]:.1%}</td><td>{r["precision"]:.1%}</td><td>{r["pair_recall"]:.1%}</td><td>{r["ap50_101pt_conf_floor_005"]:.1%}</td></tr>' for name,r in results.items())
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Crowd detector / GPU pilot</title><style>body{{background:#0b1220;color:#e9eef5;font:16px Segoe UI;margin:24px auto;padding:0 20px;max-width:1200px}}h1{{font-size:30px}}p{{line-height:1.6;color:#b5c6dd}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #34445b}}.table{{overflow:auto}}a{{color:#67d6ee}}</style><h1>Does overlap-preserving supervision help?</h1><p>512 CrowdHuman training images / 128 validation images. Local RTX 3050 GPU. Same pretrained model, data and training schedule. Development pilot: these are not paper-ready benchmark results.</p><div class="table"><table><tr><th>Run</th><th>TP</th><th>FP</th><th>Missed</th><th>Recall</th><th>Precision</th><th>Pair recovery</th><th>AP50 diagnostic</th></tr>{table}</table></div><p>{report['protocol']}</p><p>Pair recovery: both people receive distinct matches for GT pairs with IoU ≥.1. Boxes are clipped to the image. This is a custom diagnostic, not official CrowdHuman MR or JI. Confidence is fixed across models; score calibration can affect fixed-threshold counts.</p><p>Image bootstrap intervals are exploratory and do not account for possible source correlation. Consult <a href="comparison.json">full metrics</a> and each run's config/history. No gait or tracking claim follows from this experiment.</p></html>'''
    extra='<p><a href="gallery.html">Inspect selected improvements and regressions</a></p>'
    transfer=out/'wildtrack_comparison.json'
    if transfer.exists():
        data=json.loads(transfer.read_text())
        extra+='<h2>WILDTRACK transfer / development only</h2><p>'+data['note']+'</p><div class="table"><table><tr><th>Run</th><th>Matched / 521</th><th>Unmatched predictions</th><th>Recall</th></tr>'
        for name,r in data['results'].items():
            extra+=f'<tr><td><a href="wildtrack_{name}.html">{name}</a></td><td>{r["matched"]}</td><td>{r["unmatched"]}</td><td>{r["recall"]:.1%}</td></tr>'
        extra+='</table></div>'
    html=html.replace('</html>',extra+'</html>')
    html=html.replace('512 CrowdHuman training images / 128 validation images.','Mixed development cohorts; image counts are recorded per run in comparison.json. Only identical image lists are paired.')
    (out/'index.html').write_text(html,encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
