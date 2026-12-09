"""Supervised fine-tuning of the pretrained OSNet appearance encoder on real
WILDTRACK cross-camera identity labels (cameras 1-2, full 400-frame annotated
sequence), to test whether it closes the gap docs/research_log.md D35 measured
between this project's zero-shot MSMT17-pretrained signal and the 0.6-0.7 Rank-1
target.

WILDTRACK gives real personID correspondence across camera views at shared
timestamps -- this is supervised metric learning on genuine labels, not
unsupervised domain adaptation. Train/test identities are strictly disjoint (a
standard re-ID protocol, not optional): the held-out test split is never touched
during fine-tuning, so the before/after Rank-1 comparison does not leak.

Preserves the agent architecture: this only produces a new encoder checkpoint file
(weights/osnet-wildtrack-finetuned.pt). No change to CameraAgent/MatcherAgent/
Observer/TupleCentre or to the pipeline scripts; reid.appearance.PersonAppearance
can load this checkpoint exactly like the stock one once validated.

Development-set result, not a paper-ready claim. GPU required (this project's
single 6GB laptop GPU); run under .venv-gpu.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from pytorch_metric_learning import distances, losses, miners

from annotations import load_annotations
from reid.appearance import PersonAppearance, CHECKPOINT_SHA256

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Crop:
    camera: int
    person: int
    frame: str
    bbox: tuple[float, float, float, float]


def collect_crops(data: Path, cameras: tuple[int, int]) -> dict[int, list[Crop]]:
    """All (camera, person) crops, keyed by person id, across every annotated frame."""
    by_person: dict[int, list[Crop]] = defaultdict(list)
    frame_files = sorted((data / 'annotations').glob('*.json'))
    for path in frame_files:
        observations = load_annotations(path)
        for o in observations:
            if o.camera_id in cameras and o.intersects_image(1920, 1080):
                by_person[o.person_id].append(Crop(o.camera_id, o.person_id, path.stem, o.bbox))
    return dict(by_person)


def split_identities(by_person: dict[int, list[Crop]], cameras: tuple[int, int],
                     min_per_camera: int, train_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Keep only identities with enough crops in BOTH cameras to form real pairs;
    split disjoint by identity, deterministic given `seed`."""
    usable = []
    for person, crops in by_person.items():
        counts = {c: sum(crop.camera == c for crop in crops) for c in cameras}
        if all(counts.get(c, 0) >= min_per_camera for c in cameras):
            usable.append(person)
    usable.sort()
    rng = random.Random(seed)
    shuffled = usable[:]
    rng.shuffle(shuffled)
    cut = round(len(shuffled) * train_fraction)
    train_ids, test_ids = sorted(shuffled[:cut]), sorted(shuffled[cut:])
    return train_ids, test_ids


def load_crop_tensor(image_path: Path, bbox: tuple[float, float, float, float]) -> np.ndarray:
    with Image.open(image_path) as source:
        source = source.convert('RGB')
        x1, y1, x2, y2 = bbox
        box = (max(0, int(x1)), max(0, int(y1)), min(source.width, int(np.ceil(x2))), min(source.height, int(np.ceil(y2))))
        crop = source.crop(box).resize((128, 256), Image.Resampling.BILINEAR)
    return np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255.


def embed(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """OSNet's pre-classifier embedding, independent of model.training/model.loss."""
    features = model.featuremaps(x)
    v = model.global_avgpool(features)
    v = v.view(v.size(0), -1)
    if model.fc is not None:
        v = model.fc(v)
    return v


def pk_batch(by_person: dict[int, list[Crop]], ids: list[int], data: Path,
            mean: torch.Tensor, std: torch.Tensor, device: torch.device,
            people_per_batch: int, crops_per_person: int, cameras: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Each identity contributes crops_per_person crops, split as evenly as possible
    across both cameras, so every batch mines genuine cross-camera triplets instead
    of occasionally drawing all of one person's crops from a single camera."""
    chosen_ids = random.sample(ids, min(people_per_batch, len(ids)))
    half = crops_per_person // 2
    per_camera_target = [half, crops_per_person - half]
    images, labels = [], []
    for person in chosen_ids:
        for camera, k in zip(cameras, per_camera_target):
            camera_crops = [c for c in by_person[person] if c.camera == camera]
            picks = random.choices(camera_crops, k=k) if len(camera_crops) < k else random.sample(camera_crops, k)
            for crop in picks:
                image_path = data / f'images/C{crop.camera}/{crop.frame}.png'
                images.append(load_crop_tensor(image_path, crop.bbox))
                labels.append(person)
    tensor = torch.from_numpy(np.stack(images)).to(device)
    tensor = (tensor - mean) / std
    return tensor, torch.tensor(labels, device=device)


def track_embedding(model: torch.nn.Module, crops: list[Crop], data: Path,
                    mean: torch.Tensor, std: torch.Tensor, device: torch.device, max_crops: int = 8) -> np.ndarray:
    picks = crops if len(crops) <= max_crops else random.sample(crops, max_crops)
    images = [load_crop_tensor(data / f'images/C{c.camera}/{c.frame}.png', c.bbox) for c in picks]
    tensor = (torch.from_numpy(np.stack(images)).to(device) - mean) / std
    with torch.inference_mode():
        v = torch.nn.functional.normalize(embed(model, tensor), dim=1).mean(dim=0)
        v = torch.nn.functional.normalize(v, dim=0)
    return v.cpu().numpy()


def rank1_mrr(model: torch.nn.Module, test_ids: list[int], by_person: dict[int, list[Crop]],
             data: Path, cameras: tuple[int, int], mean: torch.Tensor, std: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    query_cam, gallery_cam = cameras
    queries = {p: track_embedding(model, [c for c in by_person[p] if c.camera == query_cam], data, mean, std, device)
              for p in test_ids}
    gallery = {p: track_embedding(model, [c for c in by_person[p] if c.camera == gallery_cam], data, mean, std, device)
              for p in test_ids}
    ranks = []
    for person, query_vector in queries.items():
        scored = sorted(((float(query_vector @ gallery[g]), g) for g in gallery), key=lambda item: -item[0])
        rank = next(i + 1 for i, (_, g) in enumerate(scored) if g == person)
        ranks.append(rank)
    n = len(ranks)
    return dict(n_queries=n, rank1=sum(r == 1 for r in ranks) / n, rank5=sum(r <= 5 for r in ranks) / n,
               mrr=sum(1 / r for r in ranks) / n, mean_rank=sum(ranks) / n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/wildtrack_full_c1c2')
    parser.add_argument('--device', default='0')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--steps-per-epoch', type=int, default=40)
    parser.add_argument('--people-per-batch', type=int, default=8)
    parser.add_argument('--crops-per-person', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--min-per-camera', type=int, default=3)
    parser.add_argument('--train-fraction', type=float, default=.7)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-checkpoint', type=Path, default=ROOT / 'weights/osnet-wildtrack-finetuned.pt')
    parser.add_argument('--output-report', type=Path, default=ROOT / 'results/appearance_finetune')
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    started = time.perf_counter()

    cameras = (1, 2)
    by_person = collect_crops(args.data, cameras)
    train_ids, test_ids = split_identities(by_person, cameras, args.min_per_camera, args.train_fraction, args.seed)
    print(f'{len(by_person)} people seen; {len(train_ids)} train identities, {len(test_ids)} test identities '
         f'(cross-camera, >= {args.min_per_camera} crops/camera)', flush=True)
    if len(train_ids) < args.people_per_batch or not test_ids:
        raise ValueError('Not enough cross-camera identities for the requested batch size / a non-empty test split')

    encoder = PersonAppearance(ROOT / 'weights/osnet-msmt17.pt', args.device)
    model, device, mean, std = encoder.model, encoder.device, encoder.mean, encoder.std
    base_checkpoint_sha256 = CHECKPOINT_SHA256

    baseline = rank1_mrr(model, test_ids, by_person, args.data, cameras, mean, std, device)
    print('Baseline (pretrained, no fine-tuning):', json.dumps(baseline), flush=True)

    optimizer = torch.optim.Adam((p for name, p in model.named_parameters() if not name.startswith('classifier')), lr=args.lr)
    distance = distances.CosineSimilarity()
    miner = miners.TripletMarginMiner(margin=.2, type_of_triplets='semihard', distance=distance)
    criterion = losses.TripletMarginLoss(margin=.2, smooth_loss=True, distance=distance)

    history = []
    for epoch in range(args.epochs):
        model.train()
        epoch_loss, epoch_triplets = 0., 0
        for step in range(args.steps_per_epoch):
            images, labels = pk_batch(by_person, train_ids, args.data, mean, std, device,
                                      args.people_per_batch, args.crops_per_person, cameras)
            optimizer.zero_grad()
            embeddings = torch.nn.functional.normalize(embed(model, images), dim=1)
            triplets = miner(embeddings, labels)
            loss = criterion(embeddings, labels, triplets)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss)
            epoch_triplets += triplets[0].numel() if isinstance(triplets, tuple) else len(triplets)
        mean_loss = epoch_loss / args.steps_per_epoch
        history.append(dict(epoch=epoch, mean_loss=mean_loss, mean_triplets_mined=epoch_triplets / args.steps_per_epoch))
        print(f'epoch {epoch}: mean_loss={mean_loss:.4f} mean_triplets_mined={epoch_triplets/args.steps_per_epoch:.1f}', flush=True)

    finetuned = rank1_mrr(model, test_ids, by_person, args.data, cameras, mean, std, device)
    print('Fine-tuned (held-out test identities, never seen in training):', json.dumps(finetuned), flush=True)

    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_checkpoint)
    args.output_report.mkdir(parents=True, exist_ok=True)
    report = dict(
        schema_version=1, note=__doc__.strip(),
        base_checkpoint='weights/osnet-msmt17.pt', base_checkpoint_sha256=base_checkpoint_sha256,
        output_checkpoint=str(args.output_checkpoint), cameras=list(cameras),
        people_total=len(by_person), train_identities=len(train_ids), test_identities=len(test_ids),
        min_crops_per_camera=args.min_per_camera, train_fraction=args.train_fraction, seed=args.seed,
        epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
        people_per_batch=args.people_per_batch, crops_per_person=args.crops_per_person, lr=args.lr,
        history=history, baseline_rank1_mrr=baseline, finetuned_rank1_mrr=finetuned,
        elapsed_seconds=time.perf_counter() - started)
    (args.output_report / 'run.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(baseline=baseline, finetuned=finetuned), indent=2))


if __name__ == '__main__':
    main()
