"""OSNet-based person appearance: the pretrained encoder and cross-camera pair scoring built
on it. Merged from the former person_appearance/appearance_scoring modules -- one signal, two
consumers in the same file. The BoT-SORT appearance veto stays in its own module
(appearance_tracking.py): it subclasses ultralytics' BOTSORT/BOTrack at class-definition time,
so importing it always pulls in ultralytics -- keeping it separate preserves this package's
convention that plain appearance scoring stays usable without the ML/GPU dependencies.
"""

import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np

CHECKPOINT_SHA256='cf55163d78fc44c62c82f85ab62d39f10438679b5abe8c698ae08cfa84aa6e18'
REVISION='a5c5cc037c24235cda3b21085b93ad77c9616224'
FILENAME='osnet_x0_25_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth'
SIZE=9336983
FULL_FILENAME='osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth'
FULL_SHA256='48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727'
FULL_SIZE=17273805


def prepare(path: Path, full: bool = False, verify: bool = True) -> Path:
    filename, size, digest = (FULL_FILENAME,FULL_SIZE,FULL_SHA256) if full else (FILENAME,SIZE,CHECKPOINT_SHA256)
    if not path.exists():
        url=f'https://huggingface.co/kaiyangzhou/osnet/resolve/{REVISION}/{filename}'
        with urllib.request.urlopen(url,timeout=60) as response:
            content=response.read(size+1)
        if len(content)!=size or hashlib.sha256(content).hexdigest()!=digest:
            raise ValueError('OSNet download failed pinned size/hash validation')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(content)
    if verify and (path.stat().st_size!=size or hashlib.sha256(path.read_bytes()).hexdigest()!=digest):
        raise ValueError('OSNet checkpoint does not match verified author release')
    return path


class PersonAppearance:
    def __init__(self, path: Path, device: str='0', full: bool=False, verify: bool=True):
        import torch
        from third_party.osnet import OSNet, OSBlock
        self.torch=torch
        self.device=torch.device('cpu' if device=='cpu' else f'cuda:{device}')
        state=torch.load(prepare(path,full,verify),map_location='cpu',weights_only=True)
        state=state.get('state_dict',state)
        state={key.removeprefix('module.'):value for key,value in state.items()}
        self.model=OSNet(num_classes=state['classifier.weight'].shape[0],
                         blocks=[OSBlock]*3,layers=[2]*3,channels=[64,256,384,512] if full else [16,64,96,128])
        self.model.load_state_dict(state,strict=True)
        self.model.to(self.device).eval()
        self.mean=torch.tensor([.485,.456,.406],device=self.device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=self.device)[None,:,None,None]
        self.calls=0

    def encode(self, image: Path, detections):
        import numpy as np
        from PIL import Image
        if not detections:return np.zeros((0,512),np.float32)
        with Image.open(image) as source:
            source=source.convert('RGB');crops=[]
            for detection in detections:
                x1,y1,x2,y2=detection.bbox
                box=(max(0,int(x1)),max(0,int(y1)),min(source.width,int(np.ceil(x2))),min(source.height,int(np.ceil(y2))))
                if box[2]<=box[0] or box[3]<=box[1]:raise ValueError('Person crop has no visible area')
                crop=source.crop(box).resize((128,256),Image.Resampling.BILINEAR)
                crops.append(np.asarray(crop,dtype=np.float32).transpose(2,0,1)/255.)
        outputs=[]
        with self.torch.inference_mode():
            for start in range(0,len(crops),32):
                tensor=self.torch.from_numpy(np.stack(crops[start:start+32])).to(self.device)
                features=self.model((tensor-self.mean)/self.std)
                outputs.append(self.torch.nn.functional.normalize(features,dim=1).cpu().numpy())
        self.calls+=1
        return np.concatenate(outputs)


# --- cross-camera pair scoring on top of OSNet embeddings --------------------------------

class _Detection:
    __slots__ = ('bbox',)

    def __init__(self, bbox):
        self.bbox = bbox


def _frame_embeddings(track, encoder, image_root: Path, max_frames: int | None):
    by_frame: dict[str, list] = {}
    for sample in track.samples:
        by_frame.setdefault(sample.frame_id, []).append(sample.bbox)
    items = list(by_frame.items())
    if max_frames and len(items) > max_frames:
        step = max(1, len(items) // max_frames)
        items = items[::step][:max_frames]
    feats = []
    for frame_id, boxes in items:
        image = image_root / f'images/C{track.camera_id}/{frame_id}.png'
        if not image.exists():
            continue
        feats.append(encoder.encode(image, [_Detection(tuple(box)) for box in boxes]))
    if not feats:
        return None
    return np.concatenate(feats)


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError('Cannot normalize a zero appearance vector')
    return vector / norm


def compute_camera_bias(tracks, encoder, image_root: Path, max_frames_per_track: int = 8) -> dict:
    """Unsupervised per-camera mean OSNet embedding, for post-hoc bias correction.

    Uses every track's camera ID only, never a person identity label."""
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    for track in tracks:
        if not track.samples:
            continue
        feats = _frame_embeddings(track, encoder, image_root, max_frames_per_track)
        if feats is None:
            continue
        sums[track.camera_id] = sums.get(track.camera_id, np.zeros(feats.shape[1])) + feats.sum(axis=0)
        counts[track.camera_id] = counts.get(track.camera_id, 0) + len(feats)
    if not counts:
        raise ValueError('No tracks with usable frames to estimate camera bias')
    return {camera: sums[camera] / counts[camera] for camera in counts}


class AppearanceSubsequenceScorer:
    """Mean-pooled per-track OSNet cosine similarity, optionally camera-bias-corrected."""

    name = 'osnet_camera_centered_mean_cosine_v1'

    def __init__(self, encoder, image_root: Path, camera_bias: dict | None = None,
                 max_frames_per_track: int = 8):
        self.encoder, self.image_root = encoder, Path(image_root)
        self.camera_bias = dict(camera_bias or {})
        self.max_frames_per_track = max_frames_per_track
        self._cache: dict = {}
        self.calls = 0

    def _embedding(self, track):
        if track.key not in self._cache:
            feats = _frame_embeddings(track, self.encoder, self.image_root, self.max_frames_per_track)
            if feats is None:
                self._cache[track.key] = None
            else:
                mean = feats.mean(axis=0)
                bias = self.camera_bias.get(track.camera_id)
                if bias is not None:
                    mean = mean - bias
                self._cache[track.key] = _normalize(mean)
        return self._cache[track.key]

    def score(self, first, second) -> float | None:
        self.calls += 1
        a, b = self._embedding(first), self._embedding(second)
        if a is None or b is None:
            return None
        return float(np.clip(a @ b, 0, 1))


class ZScoreFusedScorer:
    """Fuses PairScorers by z-score normalizing each against its own candidate-pair
    population before combining. Raw scores from different scorers are not on a
    comparable scale, so simple mean/max over raw scores lets the larger-scale scorer
    dominate; z-scoring against each scorer's own cross-camera candidate distribution
    fixes that. Must be `calibrate`-d before use."""

    def __init__(self, scorers, combine: str = 'max'):
        if len(scorers) < 2:
            raise ValueError('Fusion needs at least two scorers')
        if combine not in ('max', 'mean', 'sum'):
            raise ValueError('Unsupported fusion rule')
        self.scorers, self.combine = list(scorers), combine
        self._stats: list[tuple[float, float]] | None = None
        self.calls = 0

    @property
    def name(self) -> str:
        return f'{self.combine}(' + ','.join(f'z[{s.name}]' for s in self.scorers) + ')'

    def calibrate(self, tracks) -> None:
        """Estimate each scorer's mean/std over every cross-camera pair among `tracks`.
        Unsupervised: uses camera ID only, not which pairs are the same real person."""
        by_camera: dict[int, list] = {}
        for track in tracks:
            by_camera.setdefault(track.camera_id, []).append(track)
        cameras = sorted(by_camera)
        stats = []
        for scorer in self.scorers:
            values = []
            for i, camera_a in enumerate(cameras):
                for camera_b in cameras[i + 1:]:
                    for a in by_camera[camera_a]:
                        for b in by_camera[camera_b]:
                            score = scorer.score(a, b)
                            if score is not None:
                                values.append(score)
            if len(values) < 2:
                raise ValueError(f'Not enough scored candidate pairs to calibrate {scorer.name}')
            array = np.array(values, dtype=np.float64)
            stats.append((float(array.mean()), float(array.std()) or 1.0))
        self._stats = stats

    def score(self, first, second) -> float | None:
        if self._stats is None:
            raise RuntimeError('ZScoreFusedScorer must be calibrated before scoring')
        self.calls += 1
        z_values = []
        for scorer, (mean, std) in zip(self.scorers, self._stats):
            raw = scorer.score(first, second)
            if raw is None:
                continue
            z_values.append((raw - mean) / std)
        if not z_values:
            return None
        if self.combine == 'max':
            combined = max(z_values)
        elif self.combine == 'sum':
            combined = float(sum(z_values))
        else:
            combined = float(sum(z_values) / len(z_values))
        # MatchResult requires a score in [0, 1]; a z-score is unbounded, so squash it
        # with a logistic function (rank-preserving) rather than clipping, which would
        # flatten most of the population to the boundary.
        return float(1. / (1. + np.exp(-combined)))


