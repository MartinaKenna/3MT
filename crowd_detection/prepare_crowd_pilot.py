"""Download a reproducible CrowdHuman pilot from a pinned public archive mirror."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT/'data/crowd_pilot'
REV = 'd97203da87e348ea69f7a7633a57c21a956120a6'
BASE = f'https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/{REV}/'


def fetch(name):
    path=DEST/name
    if not path.exists():
        print(f'Downloading {name}',flush=True)
        with urllib.request.urlopen(BASE+name+'?download=true',timeout=120) as response, path.with_suffix('.part').open('wb') as out:
            shutil.copyfileobj(response,out,1024*1024)
        path.with_suffix('.part').rename(path)
    return path


def main(train_count=512,val_count=128):
    """Same deterministic hash-sorted selection as the original 512/128 pilot: chosen=sorted(...)[:count]
    is prefix-stable, so a larger count is a strict superset of the smaller pilot, not a different sample."""
    DEST.mkdir(parents=True,exist_ok=True)
    names=['annotation_train.odgt','annotation_val.odgt','CrowdHuman_train01.zip','CrowdHuman_val.zip']
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch,names))
    manifest=dict(source=BASE, official_documentation='https://www.crowdhuman.org/download.html',
                  purpose='Development pilot, not a full benchmark or untouched final test',splits={})
    for split,count,archive in [('train',train_count,'CrowdHuman_train01.zip'),('val',val_count,'CrowdHuman_val.zip')]:
        labels={r['ID']:r for r in map(json.loads,(DEST/f'annotation_{split}.odgt').read_text().splitlines())}
        with zipfile.ZipFile(DEST/archive) as z:
            available={Path(n).stem:n for n in z.namelist() if n.lower().endswith('.jpg')}
            chosen=sorted(labels.keys() & available.keys(),key=lambda s:hashlib.sha256(('pilot-v1:'+s).encode()).hexdigest())[:count]
            rows=[]
            for identity in chosen:
                data=z.read(available[identity]); path=DEST/'images'/split/f'{identity}.jpg';path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
                rows.append(dict(**labels[identity],image=str(path.relative_to(DEST)),sha256=hashlib.sha256(data).hexdigest()))
        (DEST/f'{split}.json').write_text(json.dumps(rows))
        manifest['splits'][split]=dict(count=len(rows),ids=chosen,annotation_sha256=hashlib.sha256((DEST/f'annotation_{split}.odgt').read_bytes()).hexdigest())
        print(f'Prepared {split}: {len(rows)}',flush=True)
    assert not set(manifest['splits']['train']['ids']) & set(manifest['splits']['val']['ids'])
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-count',type=int,default=512)
    parser.add_argument('--val-count',type=int,default=128)
    args=parser.parse_args()
    main(args.train_count,args.val_count)
