"""Second iteration of finetune_appearance_wildtrack.py (D36), adding the standard
"Bag of Tricks" re-ID training recipe (Luo et al., CVPR-W 2019 -- found via literature
search after D36): warmup learning rate, random erasing augmentation, and a BNNeck
splitting the embedding used for triplet loss from the one used for an auxiliary
ID-classification loss with label smoothing. Same data, same train/test identity
split (identical seed) as D36, so the two results are directly comparable.

"Last stride" and center loss (also part of that recipe) are intentionally skipped:
last-stride is a ResNet-specific change with no direct OSNet analogue, and center
loss adds a second optimizer/learnable-centers mechanism whose payoff in the
ablation was smaller than BNNeck's -- not worth the added complexity for a single
fine-tuning pass on this small dataset.

Preserves the agent architecture; only produces a new encoder checkpoint file.
Development-set result, not a paper-ready claim. GPU required, run under .venv-gpu.
"""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from pytorch_metric_learning import distances, losses, miners

from finetune_appearance_wildtrack import (
    collect_crops, split_identities, load_crop_tensor, embed, rank1_mrr, ROOT,
)
from reid.appearance import PersonAppearance, CHECKPOINT_SHA256


def random_erase(image: np.ndarray, probability: float = .5, area_range=(.02, .2), aspect_range=(.3, 3.3)) -> np.ndarray:
    """Zhong et al. 2017 random erasing: occlude a random rectangle with the
    per-channel dataset mean, forcing the encoder to not rely on any one region."""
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


def pk_batch_augmented(by_person: dict, ids: list[int], data: Path, mean: torch.Tensor, std: torch.Tensor,
                       device: torch.device, people_per_batch: int, crops_per_person: int,
                       cameras: tuple[int, int], erase_probability: float) -> tuple[torch.Tensor, torch.Tensor]:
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
                array = load_crop_tensor(image_path, crop.bbox)
                array = random_erase(array, erase_probability)
                images.append(array)
                labels.append(person)
    tensor = torch.from_numpy(np.stack(images)).to(device)
    tensor = (tensor - mean) / std
    return tensor, torch.tensor(labels, device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/wildtrack_full_c1c2')
    parser.add_argument('--device', default='0')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--steps-per-epoch', type=int, default=40)
    parser.add_argument('--people-per-batch', type=int, default=8)
    parser.add_argument('--crops-per-person', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3.5e-4, help='Peak LR after warmup (BoT uses a higher peak than D36 fixed-LR)')
    parser.add_argument('--erase-probability', type=float, default=.5)
    parser.add_argument('--label-smoothing', type=float, default=.1)
    parser.add_argument('--id-loss-weight', type=float, default=1.0)
    parser.add_argument('--triplet-weight', type=float, default=1.0)
    parser.add_argument('--min-per-camera', type=int, default=3)
    parser.add_argument('--train-fraction', type=float, default=.7)
    parser.add_argument('--seed', type=int, default=0, help='Same default as D36 for a directly comparable split')
    parser.add_argument('--output-checkpoint', type=Path, default=ROOT / 'weights/osnet-wildtrack-finetuned-v2.pt')
    parser.add_argument('--output-report', type=Path, default=ROOT / 'results/appearance_finetune_v2')
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    started = time.perf_counter()

    cameras = (1, 2)
    by_person = collect_crops(args.data, cameras)
    train_ids, test_ids = split_identities(by_person, cameras, args.min_per_camera, args.train_fraction, args.seed)
    train_index = {person: index for index, person in enumerate(train_ids)}
    print(f'{len(by_person)} people seen; {len(train_ids)} train identities, {len(test_ids)} test identities', flush=True)

    encoder = PersonAppearance(ROOT / 'weights/osnet-msmt17.pt', args.device)
    model, device, mean, std = encoder.model, encoder.device, encoder.mean, encoder.std
    embedding_dim = model.feature_dim

    baseline = rank1_mrr(model, test_ids, by_person, args.data, cameras, mean, std, device)
    print('Baseline (pretrained, no fine-tuning):', json.dumps(baseline), flush=True)

    bnneck = torch.nn.BatchNorm1d(embedding_dim).to(device)
    bnneck.bias.requires_grad_(False)  # BoT recipe: no-bias BNNeck, as in the original paper.
    classifier = torch.nn.Linear(embedding_dim, len(train_ids), bias=False).to(device)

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
        return args.lr * .5 * (1 + np.cos(np.pi * progress))  # cosine decay after warmup

    history = []
    for epoch in range(args.epochs):
        model.train()
        bnneck.train()
        current_lr = lr_at(epoch)
        for group in optimizer.param_groups:
            group['lr'] = current_lr
        epoch_triplet_loss, epoch_id_loss, epoch_triplets = 0., 0., 0
        for step in range(args.steps_per_epoch):
            images, labels = pk_batch_augmented(by_person, train_ids, args.data, mean, std, device,
                                                args.people_per_batch, args.crops_per_person, cameras,
                                                args.erase_probability)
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

    finetuned = rank1_mrr(model, test_ids, by_person, args.data, cameras, mean, std, device)
    print('Fine-tuned v2 (held-out test identities, never seen in training):', json.dumps(finetuned), flush=True)

    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_checkpoint)
    args.output_report.mkdir(parents=True, exist_ok=True)
    report = dict(
        schema_version=1, note=__doc__.strip(),
        base_checkpoint='weights/osnet-msmt17.pt', base_checkpoint_sha256=CHECKPOINT_SHA256,
        output_checkpoint=str(args.output_checkpoint), cameras=list(cameras),
        people_total=len(by_person), train_identities=len(train_ids), test_identities=len(test_ids),
        recipe='warmup+cosine-decay LR, random erasing, BNNeck + ID loss (label smoothing) + triplet (soft-margin, semihard mining)',
        epochs=args.epochs, warmup_epochs=args.warmup_epochs, peak_lr=args.lr,
        erase_probability=args.erase_probability, label_smoothing=args.label_smoothing,
        history=history, baseline_rank1_mrr=baseline, finetuned_rank1_mrr=finetuned,
        elapsed_seconds=time.perf_counter() - started)
    (args.output_report / 'run.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(baseline=baseline, finetuned_v2=finetuned), indent=2))


if __name__ == '__main__':
    main()
