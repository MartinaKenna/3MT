"""Supervised fine-tuning of the pretrained OSNet appearance encoder on real MTMMC
cross-camera identity labels (scene s01, all 16 cameras), replicating the exact
training recipe already validated on WILDTRACK (finetune_appearance_wildtrack_v2.py,
D36 Bag-of-Tricks recipe: warmup+cosine LR, random erasing, BNNeck + ID loss with
label smoothing + semihard triplet mining) but on MTMMC's own ground-truth person
IDs instead of WILDTRACK's.

Motivation (docs/research_log.md D52 and the follow-up literature check): the first
real MTMMC GT-oracle matching test used the WILDTRACK-finetuned encoder zero-shot on
MTMMC (a cross-dataset transfer, D52) and recovered only 8-11 of 76 true cross-camera
links. The MTMMC paper's own best multi-camera baseline (hierarchical clustering over
tracklet-level appearance features, same association paradigm this project's Matcher
'clustering' mode already implements) reaches 41.6-43.5 IDF1 using a Re-ID encoder
trained on MTMMC's own identities (in-domain Rank-1 76.0%, AGW model) rather than a
cross-dataset transfer. This script closes that specific, identified gap: it does not
change CameraAgent/MatcherAgent/Observer/TupleCentre at all, it only produces a new
encoder checkpoint, exactly like the WILDTRACK fine-tuning did.

Unlike WILDTRACK's fixed 2-camera protocol, MTMMC has 16 cameras per scenario, so
training batches draw crops for each identity from every camera that identity
appears in (not a fixed pair) to maximize cross-camera triplet diversity. Evaluation
still reports Rank-1/MRR on one held-out, high-overlap camera pair (default 14/16,
confirmed via direct inspection to share real cross-camera identities) so the
before/after numbers stay directly comparable to the WILDTRACK protocol's reporting
style.

Train/test identities are strictly disjoint, same as WILDTRACK. Development-set
result, not a paper-ready claim -- MTMMC access/redistribution terms mean this
checkpoint and any extracted crops must stay out of version control and must not be
shared outside this project. GPU required for a real run; CPU only for the smoke test.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import tarfile
import time

import numpy as np
from PIL import Image
import torch
from pytorch_metric_learning import distances, losses, miners

from finetune_appearance_wildtrack import load_crop_tensor, embed
from reid.appearance import PersonAppearance, CHECKPOINT_SHA256

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Crop:
    camera: int
    person: int
    frame: int
    bbox: tuple[float, float, float, float]


def parse_gt(tar: tarfile.TarFile, cameras: list[int], frame_start: int, frame_end: int,
            image_size: tuple[int, int] = (1920, 1080)) -> dict[tuple[int, int], list]:
    """Same convention as mtmmc_gt_appearance_matching_eval.py's parse_gt: drop boxes
    with no visible-area intersection with the frame instead of crashing the encoder
    on a zero-area crop later."""
    width_px, height_px = image_size
    rows: dict[tuple[int, int], list] = {}
    dropped = 0
    targets = {f's01/c{cam:02d}/gt/gt.txt': cam for cam in cameras}
    for member in tar:
        if member.name not in targets:
            continue
        camera = targets[member.name]
        content = tar.extractfile(member).read().decode('utf-8', errors='replace')
        for line in content.splitlines():
            parts = line.split(',')
            if len(parts) < 6:
                continue
            frame = int(parts[0])
            if not (frame_start <= frame < frame_end):
                continue
            person = int(parts[1])
            left, top, width, height = (float(v) for v in parts[2:6])
            x1, y1, x2, y2 = left, top, left + width, top + height
            if not (max(0, x1) < min(width_px, x2) and max(0, y1) < min(height_px, y2)):
                dropped += 1
                continue
            rows.setdefault((camera, person), []).append((frame, (x1, y1, x2, y2)))
    if dropped:
        print(f'parse_gt: dropped {dropped} rows with no visible-area intersection with the '
             f'{width_px}x{height_px} frame', flush=True)
    return rows


def sample_evenly(items: list, k: int) -> list:
    if len(items) <= k:
        return items
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


def collect_crops(tar_path: Path, cameras: list[int], frame_start: int, frame_end: int,
                  max_crops_per_track: int, work_dir: Path) -> dict[int, list[Crop]]:
    """All crops across every requested camera, keyed by person id (not by (camera,
    person) -- unlike the matching-eval script, training needs one pool per identity
    spanning every camera it appears in). Extracts only the specific (camera, frame)
    images actually sampled, cached under work_dir exactly like the matching-eval
    script, with the same corrupted-cache guard (a truncated file from an earlier
    interrupted run must not be silently trusted)."""
    with tarfile.open(tar_path, mode='r') as tar:
        rows_by_track = parse_gt(tar, cameras, frame_start, frame_end)
    sampled = {key: sample_evenly(sorted(val), max_crops_per_track) for key, val in rows_by_track.items()}
    needed_images = {(camera, frame) for (camera, _), picks in sampled.items() for frame, _ in picks}

    def cached_and_valid(path: Path) -> bool:
        if not path.exists() or path.stat().st_size == 0:
            return False
        try:
            with Image.open(path) as probe:
                probe.load()
            return True
        except OSError:
            return False

    to_extract = {(camera, frame) for camera, frame in needed_images
                 if not cached_and_valid(work_dir / f'images/C{camera}/{frame:08d}.png')}
    extracted = 0
    if to_extract:
        targets = {f's01/c{cam:02d}/rgb/{frame:06d}.jpg': (cam, frame) for cam, frame in to_extract}
        with tarfile.open(tar_path, mode='r') as tar:
            for member in tar:
                if member.name not in targets:
                    continue
                camera, frame = targets[member.name]
                dest = work_dir / f'images/C{camera}/{frame:08d}.png'
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source:
                    with Image.open(source) as image:
                        image.convert('RGB').save(dest, format='PNG')
                extracted += 1
    print(f'collect_crops: extracted {extracted} new images, reused {len(needed_images) - len(to_extract)} '
         f'already cached', flush=True)

    by_person: dict[int, list[Crop]] = defaultdict(list)
    for (camera, person), picks in sampled.items():
        for frame, bbox in picks:
            by_person[person].append(Crop(camera, person, frame, bbox))
    return dict(by_person)


def split_identities(by_person: dict[int, list[Crop]], min_cameras: int, min_crops_per_camera: int,
                     train_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Keep only identities seen in at least `min_cameras` distinct cameras with at
    least `min_crops_per_camera` crops each (so every kept identity can form genuine
    cross-camera triplets), then split disjoint by identity, deterministic given seed."""
    usable = []
    for person, crops in by_person.items():
        counts: dict[int, int] = defaultdict(int)
        for crop in crops:
            counts[crop.camera] += 1
        if sum(1 for c in counts.values() if c >= min_crops_per_camera) >= min_cameras:
            usable.append(person)
    usable.sort()
    rng = random.Random(seed)
    shuffled = usable[:]
    rng.shuffle(shuffled)
    cut = round(len(shuffled) * train_fraction)
    return sorted(shuffled[:cut]), sorted(shuffled[cut:])


def random_erase(image: np.ndarray, probability: float = .5, area_range=(.02, .2), aspect_range=(.3, 3.3)) -> np.ndarray:
    if random.random() > probability:
        return image
    channels, height, width = image.shape
    area = height * width
    for _ in range(10):
        target_area = random.uniform(*area_range) * area
        aspect = random.uniform(*aspect_range)
        h = int(round((target_area * aspect) ** .5))
        w = int(round((target_area / aspect) ** .5))
        if h < height and w < width:
            top = random.randint(0, height - h)
            left = random.randint(0, width - w)
            image = image.copy()
            image[:, top:top + h, left:left + w] = image.mean()
            return image
    return image


def pk_batch_augmented(by_person: dict[int, list[Crop]], ids: list[int], work_dir: Path,
                       mean: torch.Tensor, std: torch.Tensor, device: torch.device,
                       people_per_batch: int, crops_per_person: int, erase_probability: float
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Unlike WILDTRACK's fixed 2-camera split, each identity's crops_per_person crops
    are drawn from across every camera it appears in (MTMMC has up to 16), so a batch
    mines cross-camera triplets over the whole camera network, not just one pair."""
    chosen_ids = random.sample(ids, min(people_per_batch, len(ids)))
    images, labels = [], []
    for person in chosen_ids:
        pool = by_person[person]
        picks = random.choices(pool, k=crops_per_person) if len(pool) < crops_per_person \
            else random.sample(pool, crops_per_person)
        for crop in picks:
            image_path = work_dir / f'images/C{crop.camera}/{crop.frame:08d}.png'
            array = load_crop_tensor(image_path, crop.bbox)
            array = random_erase(array, erase_probability)
            images.append(array)
            labels.append(person)
    tensor = torch.from_numpy(np.stack(images)).to(device)
    tensor = (tensor - mean) / std
    return tensor, torch.tensor(labels, device=device)


def track_embedding(model: torch.nn.Module, crops: list[Crop], work_dir: Path,
                    mean: torch.Tensor, std: torch.Tensor, device: torch.device, max_crops: int = 8) -> np.ndarray:
    picks = crops if len(crops) <= max_crops else random.sample(crops, max_crops)
    images = [load_crop_tensor(work_dir / f'images/C{c.camera}/{c.frame:08d}.png', c.bbox) for c in picks]
    tensor = (torch.from_numpy(np.stack(images)).to(device) - mean) / std
    with torch.inference_mode():
        v = torch.nn.functional.normalize(embed(model, tensor), dim=1).mean(dim=0)
        v = torch.nn.functional.normalize(v, dim=0)
    return v.cpu().numpy()


def rank1_mrr(model: torch.nn.Module, test_ids: list[int], by_person: dict[int, list[Crop]],
             work_dir: Path, eval_cameras: tuple[int, int], mean: torch.Tensor, std: torch.Tensor,
             device: torch.device) -> dict:
    """Held-out Rank-1/MRR on one representative high-overlap camera pair, same metric
    definition as the WILDTRACK script, restricted to test identities that actually
    have crops in both eval cameras (not every test identity necessarily appears in
    this specific pair)."""
    model.eval()
    query_cam, gallery_cam = eval_cameras
    usable = [p for p in test_ids
             if any(c.camera == query_cam for c in by_person[p]) and any(c.camera == gallery_cam for c in by_person[p])]
    if not usable:
        return dict(n_queries=0, rank1=None, rank5=None, mrr=None, mean_rank=None,
                    note=f'No test identity has crops in both eval cameras {eval_cameras}')
    queries = {p: track_embedding(model, [c for c in by_person[p] if c.camera == query_cam], work_dir, mean, std, device)
              for p in usable}
    gallery = {p: track_embedding(model, [c for c in by_person[p] if c.camera == gallery_cam], work_dir, mean, std, device)
              for p in usable}
    ranks = []
    for person, query_vector in queries.items():
        scored = sorted(((float(query_vector @ gallery[g]), g) for g in gallery), key=lambda item: -item[0])
        rank = next(i + 1 for i, (_, g) in enumerate(scored) if g == person)
        ranks.append(rank)
    n = len(ranks)
    return dict(n_queries=n, eval_cameras=list(eval_cameras),
               rank1=sum(r == 1 for r in ranks) / n, rank5=sum(r <= 5 for r in ranks) / n,
               mrr=sum(1 / r for r in ranks) / n, mean_rank=sum(ranks) / n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tar', type=Path, required=True)
    parser.add_argument('--cameras', type=int, nargs='+', default=list(range(1, 17)))
    parser.add_argument('--eval-cameras', type=int, nargs=2, default=[14, 16],
                        help='Held-out Rank-1/MRR camera pair; default confirmed to share real cross-camera IDs.')
    parser.add_argument('--frame-start', type=int, default=0)
    parser.add_argument('--frame-end', type=int, default=7362)
    parser.add_argument('--max-crops-per-track', type=int, default=16,
                        help='Higher than the 8 used by the diagnostic matching-eval script -- '
                             'training benefits from more intra-track pose/lighting variation.')
    parser.add_argument('--min-cameras', type=int, default=2)
    parser.add_argument('--min-crops-per-camera', type=int, default=3)
    parser.add_argument('--train-fraction', type=float, default=.7)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='0')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--steps-per-epoch', type=int, default=40)
    parser.add_argument('--people-per-batch', type=int, default=8)
    parser.add_argument('--crops-per-person', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3.5e-4)
    parser.add_argument('--erase-probability', type=float, default=.5)
    parser.add_argument('--label-smoothing', type=float, default=.1)
    parser.add_argument('--id-loss-weight', type=float, default=1.0)
    parser.add_argument('--triplet-weight', type=float, default=1.0)
    parser.add_argument('--base-checkpoint', type=Path, default=ROOT / 'weights/osnet-msmt17.pt',
                        help='Base pretrained checkpoint to fine-tune from (zero-shot MSMT17 by '
                             'default; NOT the WILDTRACK-finetuned checkpoint, to avoid stacking '
                             'two different domains\' fine-tuning on top of each other unexamined).')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output-checkpoint', type=Path, default=ROOT / 'weights/osnet-mtmmc-finetuned.pt')
    parser.add_argument('--output-report', type=Path, default=ROOT / 'results/appearance_finetune_mtmmc')
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    by_person = collect_crops(args.tar, args.cameras, args.frame_start, args.frame_end,
                              args.max_crops_per_track, args.work_dir)
    train_ids, test_ids = split_identities(by_person, args.min_cameras, args.min_crops_per_camera,
                                           args.train_fraction, args.seed)
    print(f'{len(by_person)} people seen; {len(train_ids)} train identities, {len(test_ids)} test identities '
         f'(>= {args.min_cameras} cameras with >= {args.min_crops_per_camera} crops each)', flush=True)
    if len(train_ids) < args.people_per_batch:
        raise ValueError(f'Only {len(train_ids)} usable train identities, fewer than '
                         f'--people-per-batch={args.people_per_batch}')
    if not test_ids:
        raise ValueError('No usable test identities for a disjoint held-out split')

    encoder = PersonAppearance(args.base_checkpoint, args.device)
    model, device, mean, std = encoder.model, encoder.device, encoder.mean, encoder.std
    embedding_dim = model.feature_dim

    eval_cameras = tuple(args.eval_cameras)
    baseline = rank1_mrr(model, test_ids, by_person, args.work_dir, eval_cameras, mean, std, device)
    print('Baseline (pretrained, no fine-tuning):', json.dumps(baseline), flush=True)

    bnneck = torch.nn.BatchNorm1d(embedding_dim).to(device)
    bnneck.bias.requires_grad_(False)
    classifier = torch.nn.Linear(embedding_dim, len(train_ids), bias=False).to(device)
    train_index = {person: index for index, person in enumerate(train_ids)}

    params = [p for name, p in model.named_parameters() if not name.startswith('classifier')]
    params += list(bnneck.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr)

    distance = distances.CosineSimilarity()
    miner = miners.TripletMarginMiner(margin=.2, type_of_triplets='semihard', distance=distance)
    triplet_loss_fn = losses.TripletMarginLoss(margin=.2, smooth_loss=True, distance=distance)
    id_loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    def lr_at(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return args.lr * (epoch + 1) / args.warmup_epochs
        progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return args.lr * .5 * (1 + np.cos(np.pi * progress))

    history = []
    for epoch in range(args.epochs):
        model.train()
        bnneck.train()
        current_lr = lr_at(epoch)
        for group in optimizer.param_groups:
            group['lr'] = current_lr
        epoch_triplet_loss, epoch_id_loss, epoch_triplets = 0., 0., 0
        for step in range(args.steps_per_epoch):
            images, labels = pk_batch_augmented(by_person, train_ids, args.work_dir, mean, std, device,
                                                args.people_per_batch, args.crops_per_person, args.erase_probability)
            optimizer.zero_grad()
            raw_embeddings = embed(model, images)
            normalized = torch.nn.functional.normalize(raw_embeddings, dim=1)
            triplets = miner(normalized, labels)
            triplet_loss = triplet_loss_fn(normalized, labels, triplets)
            bn_embeddings = bnneck(raw_embeddings)
            logits = classifier(bn_embeddings)
            class_indices = torch.tensor([train_index[int(label)] for label in labels], device=device)
            id_loss = id_loss_fn(logits, class_indices)
            loss = args.triplet_weight * triplet_loss + args.id_loss_weight * id_loss
            loss.backward()
            optimizer.step()
            epoch_triplet_loss += triplet_loss.item()
            epoch_id_loss += id_loss.item()
            epoch_triplets += triplets[0].numel() if isinstance(triplets, tuple) else len(triplets)
        history.append(dict(epoch=epoch, lr=current_lr, mean_triplet_loss=epoch_triplet_loss / args.steps_per_epoch,
                            mean_id_loss=epoch_id_loss / args.steps_per_epoch,
                            mean_triplets_mined=epoch_triplets / args.steps_per_epoch))
        print(f'epoch {epoch}: lr={current_lr:.6f} triplet_loss={epoch_triplet_loss/args.steps_per_epoch:.4f} '
             f'id_loss={epoch_id_loss/args.steps_per_epoch:.4f} triplets_mined={epoch_triplets/args.steps_per_epoch:.1f}', flush=True)

    finetuned = rank1_mrr(model, test_ids, by_person, args.work_dir, eval_cameras, mean, std, device)
    print('Fine-tuned (held-out test identities, never seen in training):', json.dumps(finetuned), flush=True)

    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_checkpoint)
    args.output_report.mkdir(parents=True, exist_ok=True)
    report = dict(
        schema_version=1, note=__doc__.strip(),
        base_checkpoint=str(args.base_checkpoint), base_checkpoint_sha256=CHECKPOINT_SHA256,
        output_checkpoint=str(args.output_checkpoint), cameras=args.cameras, eval_cameras=list(eval_cameras),
        frame_start=args.frame_start, frame_end=args.frame_end, max_crops_per_track=args.max_crops_per_track,
        people_total=len(by_person), train_identities=len(train_ids), test_identities=len(test_ids),
        min_cameras=args.min_cameras, min_crops_per_camera=args.min_crops_per_camera,
        train_fraction=args.train_fraction, seed=args.seed,
        recipe='warmup+cosine-decay LR, random erasing, BNNeck + ID loss (label smoothing) + triplet '
              '(soft-margin, semihard mining), cross-camera batches drawn from all cameras per identity',
        epochs=args.epochs, warmup_epochs=args.warmup_epochs, peak_lr=args.lr,
        erase_probability=args.erase_probability, label_smoothing=args.label_smoothing,
        history=history, baseline_rank1_mrr=baseline, finetuned_rank1_mrr=finetuned,
        elapsed_seconds=time.perf_counter() - started)
    (args.output_report / 'run.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(baseline=baseline, finetuned=finetuned), indent=2))


if __name__ == '__main__':
    main()
