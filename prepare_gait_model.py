"""Fetch and verify the public OpenGait CASIA-E GaitSet checkpoint."""

import hashlib
from pathlib import Path
import urllib.request

from agents.observer import atomic_json

REVISION = '77eaf857afc55a17ad560a6401709b57e6789c82'
SOURCE_REVISION = '240e8cf18ae7a06f4ecd630c4e164e98ff17ae23'
CHECKPOINT_SHA256 = '8c6bd8d24650d077636fc2b2f16f0374d6bb6f7b504a6e9813197927f4daa002'
CHECKPOINT_SIZE = 50517091
URL = f'https://huggingface.co/opengait/OpenGait/resolve/{REVISION}/CASIA-E/GaitSet/GaitSet/checkpoints/GaitSet-60000.pt'


def prepare(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix('.part')
        with urllib.request.urlopen(URL, timeout=60) as response, temporary.open('wb') as output:
            count = 0
            while chunk := response.read(1024*1024):
                count += len(chunk)
                if count > CHECKPOINT_SIZE:
                    raise ValueError('Checkpoint response exceeds its published size')
                output.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
            raise ValueError('Checkpoint download failed published LFS SHA256 validation')
        temporary.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError('Checkpoint is not the pinned official OpenGait asset')
    atomic_json(path.with_suffix('.json'), dict(url=URL, sha256=CHECKPOINT_SHA256,
        hf_revision=REVISION, source_revision=SOURCE_REVISION, training_dataset='CASIA-E', iteration=60000,
        source='https://github.com/ShiqiYu/OpenGait',
        note='Public pretrained research checkpoint. No WILDTRACK fine-tuning or accuracy guarantee.'))
    return path


if __name__ == '__main__':
    print(prepare(Path(__file__).resolve().parent/'weights/gaitset-casia-e-60000.pt'))
