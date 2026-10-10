"""The gait identity pipeline: predicted silhouette extraction, pretrained GaitSet encoding,
and Matcher scorers built on top. Merged from the former silhouettes/gait_encoder/
synchronized_gait modules -- one data flow (silhouettes -> embeddings -> pair scores), so one
file. See docs/gait_integration.md for source revisions, preprocessing and parity checks.
"""

import base64
import copy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn

from agents.observer import atomic_json
from detection.evaluation import intersection_over_union
from prepare_gait_model import prepare, CHECKPOINT_SHA256


# --- silhouette extraction (YOLO-seg -> normalized 64x64 masks) --------------------------

@dataclass(frozen=True)
class SilhouetteConfig:
    model: str = 'yolo26n-seg.pt'
    image_size: int = 1280
    confidence: float = .25
    assignment_iou: float = .45
    min_foreground_pixels: int = 80
    min_masks: int = 6
    min_span_seconds: float = 2.5

    def __post_init__(self):
        if not all(math.isfinite(x) and 0 < x <= 1 for x in (self.confidence, self.assignment_iou)):
            raise ValueError('Silhouette confidence and assignment IoU must be in (0, 1]')
        if any(type(x) is not int or x < 1 for x in (self.image_size, self.min_foreground_pixels, self.min_masks)):
            raise ValueError('Silhouette dimensions and counts must be positive integers')
        if self.image_size % 32 or not math.isfinite(self.min_span_seconds) or self.min_span_seconds < 0:
            raise ValueError('Invalid segmentation image size or minimum temporal span')


def normalize_mask(mask: np.ndarray, size: int = 64) -> np.ndarray:
    """Crop foreground, preserve aspect ratio, vertically fit and horizontally center."""
    if mask.ndim != 2 or size < 1:
        raise ValueError('Expected a two-dimensional mask and positive output size')
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError('Cannot normalize an empty silhouette')
    crop = (mask[ys.min():ys.max()+1, xs.min():xs.max()+1] > 0).astype(np.uint8)
    width = max(1, round(crop.shape[1]*size/crop.shape[0]))
    resized = cv2.resize(crop, (width, size), interpolation=cv2.INTER_NEAREST)
    foreground_x = np.nonzero(resized)[1]
    center = int(np.rint(np.mean(foreground_x)))
    start = center-size//2
    result = np.zeros((size, size), dtype=np.uint8)
    left, right = max(0, start), min(width, start+size)
    result[:, left-start:right-start] = resized[:, left:right]
    return result


def normalize_gait_mask(mask: np.ndarray) -> np.ndarray:
    """OpenGait-style height fit and horizontal mass median, returning uint8 0..255.

    The starting crop is a predicted segmentation polygon's bounding region,
    not a supplied benchmark silhouette. That source difference is intentional.
    """
    if mask.ndim != 2:
        raise ValueError('Expected a two-dimensional silhouette')
    ys = np.nonzero(mask)[0]
    if not len(ys):
        raise ValueError('Cannot normalize an empty or non-image silhouette')
    cropped = (mask[ys.min():ys.max()+1] > 0).astype(np.uint8)*255
    width = max(1, int(64*cropped.shape[1]/cropped.shape[0]))
    scaled = cv2.resize(cropped, (width, 64), interpolation=cv2.INTER_CUBIC)
    mass = scaled.sum(axis=0, dtype=np.float64)
    center = int(np.searchsorted(mass.cumsum(), mass.sum()/2, side='right'))
    padded = np.pad(scaled, ((0, 0), (64, 64)))
    return padded[:, center+32:center+96].copy()


def frame_features(masks: np.ndarray) -> np.ndarray:
    """Low-resolution binary shape features, not a learned gait representation."""
    if masks.ndim != 3 or len(masks) == 0 or masks.shape[1:] != (64, 64):
        raise ValueError('Expected one or more normalized 64x64 masks')
    vectors = np.stack([cv2.resize(m.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).ravel() for m in masks])
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)


def silhouette_embedding(masks: np.ndarray) -> tuple[float, ...]:
    """Mean and variation of real silhouettes. This is not GaitSet or a trained model."""
    features = frame_features(masks)
    vector = np.concatenate((features.mean(0), features.std(0)))
    norm = np.linalg.norm(vector)
    if norm <= 1e-8:
        raise ValueError('Silhouettes contain no foreground evidence')
    return tuple(map(float, vector/norm))


def assign_masks(tracked: list[dict], boxes: list, threshold: float) -> dict[int, int]:
    """Greedy one-to-one box association; a segmentation instance is never reused."""
    candidates = sorted((-intersection_over_union(tuple(t['bbox']), tuple(box)), t['local_track_id'], index)
                        for t in tracked for index, box in enumerate(boxes))
    assigned, used = {}, set()
    for negative_iou, track, index in candidates:
        if -negative_iou < threshold:
            break
        if track not in assigned and index not in used:
            assigned[track] = index
            used.add(index)
    return assigned


def extract_evidence(tracks: list, rows: list[dict], root: Path, output: Path,
                     device: str = '0', config: SilhouetteConfig | None = None, gait_normalization: bool = False):
    from ultralytics import YOLO
    config = config or SilhouetteConfig()
    weights = root/'weights'/config.model
    if not weights.exists():
        YOLO(str(weights))  # Download the named official Ultralytics weight asset.
    signature = dict(config=asdict(config), weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    cache_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    cache = root/'results/segmentation_cache'/cache_id
    cache.mkdir(parents=True, exist_ok=True)
    evidence_dir = output/'evidence'
    evidence_dir.mkdir(parents=True, exist_ok=True)
    collected = {track.key:[] for track in tracks}
    rejected, mask_assignments, model, fresh = 0, 0, None, 0
    started = time.perf_counter()
    for row in rows:
        cached_file = cache / f"C{row['camera']}-{row['frame']}.json"
        cached = json.loads(cached_file.read_text()) if cached_file.exists() else None
        if cached is None or cached['image_sha256'] != row['image_sha256'] or cached['signature'] != signature:
            if model is None:
                model = YOLO(str(weights))
            result = model.predict(row['image'], classes=[0], conf=config.confidence, imgsz=config.image_size,
                                   device=device, verbose=False, save=False)[0]
            cached = dict(image_sha256=row['image_sha256'], signature=signature,
                          boxes=result.boxes.xyxy.cpu().tolist(),
                          polygons=[] if result.masks is None else [p.tolist() for p in result.masks.xy])
            if len(cached['boxes']) != len(cached['polygons']):
                raise RuntimeError('Segmentation boxes and instance masks are not aligned')
            atomic_json(cached_file, cached)
            fresh += 1
        assigned = assign_masks(row['tracks'], cached['boxes'], config.assignment_iou)
        mask_assignments += len(assigned)
        for track_id, index in assigned.items():
            polygon = np.asarray(cached['polygons'][index], dtype=np.float32)
            if polygon.ndim != 2 or len(polygon) < 3:
                rejected += 1
                continue
            # Work in the polygon's clipped crop, avoiding one HD mask per person.
            lo = np.floor(polygon.min(0)).astype(int).clip([0, 0], [1919, 1079])
            hi = np.ceil(polygon.max(0)).astype(int).clip([0, 0], [1919, 1079])
            if np.any(hi <= lo):
                rejected += 1
                continue
            mask = np.zeros((hi[1]-lo[1]+1, hi[0]-lo[0]+1), dtype=np.uint8)
            cv2.fillPoly(mask, [np.rint(polygon-lo).astype(np.int32)], 1)
            if mask.sum() < config.min_foreground_pixels:
                rejected += 1
                continue
            normalized = normalize_gait_mask(mask) if gait_normalization else normalize_mask(mask)
            collected[(row['camera'], track_id)].append((row['timestamp'], row['frame'], normalized))
        print(f"Silhouettes C{row['camera']} / {row['frame']}: {len(assigned)} assigned", flush=True)
    enriched, preview = [], {}
    for track in tracks:
        records = collected[track.key]
        embedding, reference = None, None
        if records:
            masks = np.stack([r[2] for r in records])
            filename = evidence_dir/f'C{track.camera_id}-T{track.local_track_id:04d}.npz'
            np.savez_compressed(filename, masks=masks, timestamps=np.array([r[0] for r in records]),
                                frames=np.array([r[1] for r in records]))
            reference = str(filename.resolve())
            enough = len(records) >= config.min_masks and records[-1][0]-records[0][0] >= config.min_span_seconds
            if enough:
                embedding = silhouette_embedding(masks)
            selected = np.linspace(0, len(masks)-1, min(8, len(masks))).astype(int)
            images = [base64.b64encode(cv2.imencode('.png', masks[i] if gait_normalization else masks[i]*255)[1]).decode() for i in selected]
        else:
            images = []
        preview[f'{track.camera_id}/{track.local_track_id}'] = dict(valid_masks=len(records), previews=images,
            status='Untrained silhouette-moment descriptor available.' if embedding else 'Insufficient silhouette evidence; no identity embedding fabricated.')
        enriched.append(replace(track, embedding=embedding, evidence_ref=reference,
                                embedding_kind='silhouette_moments_v1' if embedding else 'unavailable'))
    metadata = dict(**signature, fresh_images=fresh, mask_assignments=mask_assignments, rejected_masks=rejected,
                    normalization='height64-cubic-mass-median' if gait_normalization else 'height64-nearest-mass-mean',
                    accepted_masks=sum(len(v) for v in collected.values()),
                    tracks_with_embedding=sum(t.embedding is not None for t in enriched),
                    elapsed_seconds=time.perf_counter()-started,
                    note=('Predicted visible-instance silhouettes aligned for downstream GaitSet. '
                          'Temporary shape descriptors are replaced by the learned encoder.' if gait_normalization else
                          'Predicted visible-instance silhouettes with an untrained mean/variation descriptor, not GaitSet.'))
    atomic_json(output/'evidence_summary.json', metadata)
    return enriched, preview, metadata


# --- GaitSet encoding (inference-only, pretrained OpenGait checkpoint) -------------------

class GaitSetNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (1, 64, 128, 256)
        blocks = []
        for index in range(3):
            kernel = 5 if index == 0 else 3
            layers = [nn.Conv2d(channels[index], channels[index+1], kernel, padding=kernel//2, bias=False),
                      nn.LeakyReLU(), nn.Conv2d(channels[index+1], channels[index+1], 3, padding=1, bias=False),
                      nn.LeakyReLU()]
            if index < 2:
                layers.append(nn.MaxPool2d(2))
            blocks.append(nn.Sequential(*layers))
        self.frame_blocks = nn.ModuleList(blocks)
        self.global_block2 = copy.deepcopy(blocks[1])
        self.global_block3 = copy.deepcopy(blocks[2])
        self.part_projection = nn.Parameter(torch.zeros(62, 256, 256))

    def load_opengait(self, checkpoint: dict) -> None:
        mapping = {}
        for block in range(3):
            for layer in (0, 2):
                mapping[f'set_block{block+1}.forward_block.{layer}.conv.weight'] = f'frame_blocks.{block}.{layer}.weight'
        for block in (2, 3):
            for layer in (0, 2):
                mapping[f'gl_block{block}.{layer}.conv.weight'] = f'global_block{block}.{layer}.weight'
        mapping['Head.fc_bin'] = 'part_projection'
        if set(checkpoint) != set(mapping):
            raise ValueError('Checkpoint keys do not exactly match the supported GaitSet architecture')
        self.load_state_dict({mapping[key]:value for key, value in checkpoint.items()}, strict=True)

    @staticmethod
    def pool(feature):
        parts = []
        for bins in (16, 8, 4, 2, 1):
            stripes = feature.reshape(1, 256, bins, -1)
            parts.append(stripes.mean(-1) + stripes.max(-1).values)
        return torch.cat(parts, dim=-1)

    def forward(self, silhouettes):
        # T is treated as the frame batch; temporal max yields one sequence.
        first = self.frame_blocks[0](silhouettes)
        global_feature = self.global_block2(first.max(0, keepdim=True).values)
        second = self.frame_blocks[1](first)
        global_feature = self.global_block3(global_feature + second.max(0, keepdim=True).values)
        third = self.frame_blocks[2](second).max(0, keepdim=True).values
        parts = torch.cat((self.pool(third), self.pool(global_feature+third)), dim=-1)
        return torch.einsum('ncp,pco->nop', parts, self.part_projection)


class GaitSetEncoder:
    kind = 'opengait_gaitset_casiae_partcos_v1'

    def __init__(self, checkpoint: Path, device: str = '0'):
        self.checkpoint = prepare(checkpoint)
        self.device = torch.device('cpu' if device == 'cpu' else f'cuda:{device}')
        self.network = GaitSetNetwork()
        state = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        self.network.load_opengait(state['model'])
        self.network.to(self.device).eval()
        self.calls = 0

    @torch.inference_mode()
    def encode(self, masks: np.ndarray) -> tuple[float, ...]:
        if masks.ndim != 3 or masks.shape[1:] != (64, 64) or not len(masks):
            raise ValueError('GaitSet requires a non-empty T x 64 x 64 silhouette sequence')
        if not np.isfinite(masks).all() or masks.min() < 0 or masks.max() > 255:
            raise ValueError('Silhouettes must have finite intensities in [0, 255]')
        pixels = masks.astype(np.float32)
        if pixels.max() > 1:
            pixels /= 255.
        if not pixels[:, :, 10:-10].any():
            raise ValueError('Empty silhouettes cannot supply gait identity evidence')
        tensor = torch.from_numpy(pixels[:, None, :, 10:-10].copy()).to(self.device)
        parts = self.network(tensor)[0]
        # Flattening unit-normalized parts makes cosine the mean part cosine.
        parts = torch.nn.functional.normalize(parts, dim=0)
        vector = parts.flatten()
        vector = torch.nn.functional.normalize(vector, dim=0)
        if not torch.isfinite(vector).all() or vector.norm() == 0:
            raise RuntimeError('GaitSet produced invalid identity evidence')
        self.calls += 1
        return tuple(map(float, vector.cpu().numpy()))

    def enrich(self, tracks: list, minimum_masks: int = 6, minimum_span: float = 2.5):
        started = time.perf_counter()
        result = []
        for track in tracks:
            embedding = None
            if track.evidence_ref:
                with np.load(track.evidence_ref, allow_pickle=False) as evidence:
                    masks, times = evidence['masks'], evidence['timestamps']
                    if len(masks) >= minimum_masks and times[-1]-times[0] >= minimum_span:
                        embedding = self.encode(masks)
            result.append(replace(track, embedding=embedding,
                                  embedding_kind=self.kind if embedding else 'unavailable'))
        return result, dict(kind=self.kind, checkpoint_sha256=CHECKPOINT_SHA256,
            training_dataset='CASIA-E', dimension=15872, tracks_encoded=sum(t.embedding is not None for t in result),
            elapsed_seconds=time.perf_counter()-started, min_masks=minimum_masks, min_span=minimum_span,
            note='Actual pretrained GaitSet inference. CASIA-E to WILDTRACK transfer is unvalidated; no claim of correct identities.')


# --- Matcher pair scorers built on GaitSet -----------------------------------------------

class GaitSetSubsequenceScorer:
    """Heavier re-encoding of silhouette subsets, not a trained pair cross-encoder."""

    name = 'gaitset_interleaved_subsequence_cosine_v1'

    def __init__(self, encoder: GaitSetEncoder, minimum_masks: int = 6):
        if type(minimum_masks) is not int or minimum_masks < 2:
            raise ValueError('Subsequence scoring needs at least two masks')
        self.encoder, self.minimum_masks = encoder, minimum_masks
        self._cache = {}
        self.calls = 0

    def _views(self, track):
        if not track.evidence_ref:
            return None
        if track.key not in self._cache:
            with np.load(track.evidence_ref, allow_pickle=False) as evidence:
                masks = evidence['masks']
            if len(masks) < self.minimum_masks:
                return None
            self._cache[track.key] = np.array([self.encoder.encode(masks[::2]), self.encoder.encode(masks[1::2])])
        return self._cache[track.key]

    def score(self, first, second) -> float | None:
        self.calls += 1
        a, b = self._views(first), self._views(second)
        if a is None or b is None:
            return None
        # Conservative worst agreement across the four subset pairings. Not calibrated.
        return float(np.clip((a @ b.T).min(), 0, 1))


class SynchronizedGaitScorer:
    """Re-encode common observations; abstain when their temporal support is short.

    Exact timestamps are appropriate for the synchronized WILDTRACK archive.
    This is an evidence-control experiment, not a calibrated identity model.
    """

    name = 'gaitset_synchronized_interleaved_cosine_v1'

    def __init__(self, encoder, minimum_masks: int = 6, minimum_span: float = 2.5):
        if type(minimum_masks) is not int or minimum_masks < 2:
            raise ValueError('At least two shared masks are required')
        if not math.isfinite(minimum_span) or minimum_span < 0:
            raise ValueError('Minimum span must be finite and nonnegative')
        self.encoder = encoder
        self.minimum_masks, self.minimum_span = minimum_masks, minimum_span
        self.calls = 0
        self.diagnostics = []

    @staticmethod
    def _load(track):
        with np.load(track.evidence_ref, allow_pickle=False) as evidence:
            masks, times = evidence['masks'], evidence['timestamps']
        if (times.ndim != 1 or len(times) != len(masks)
                or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
            raise ValueError('Evidence timestamps must be finite, unique and ordered')
        return masks, times

    def score(self, first, second) -> float | None:
        self.calls += 1
        detail = dict(pair=[first.key, second.key], shared_masks=0, shared_span=0., score=None)
        self.diagnostics.append(detail)
        if not first.evidence_ref or not second.evidence_ref:
            detail['reason'] = 'Missing silhouette evidence'
            return None
        a, ta = self._load(first)
        b, tb = self._load(second)
        times, ia, ib = np.intersect1d(ta, tb, assume_unique=True, return_indices=True)
        span = float(times[-1]-times[0]) if len(times) else 0.
        detail.update(shared_masks=len(times), shared_span=span)
        if len(times) < self.minimum_masks or span < self.minimum_span:
            detail['reason'] = 'Insufficient shared temporal support'
            return None
        vectors = []
        for masks in (a[ia], b[ib]):
            vectors.append(np.array([self.encoder.encode(masks[::2]), self.encoder.encode(masks[1::2])]))
        similarities = vectors[0] @ vectors[1].T
        score = float(np.clip(similarities.min(), 0, 1))
        detail.update(score=score, subset_cosines=similarities.tolist())
        return score
