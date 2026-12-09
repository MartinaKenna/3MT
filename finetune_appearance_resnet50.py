"""Heavier-backbone variant of D37's appearance fine-tuning: ResNet50 (ImageNet
pretrained, ~25M params) instead of OSNet x0_25 (~2.2M params), with the standard
re-ID adaptation (last-stride=1, per Luo et al.'s "Bag of Tricks" baseline -- the
same paper D37's training recipe already follows) plus the identical BoT recipe
(warmup+cosine LR, random erasing, BNNeck + ID loss + triplet) already validated
there. Same data, same identity split (same seed) as D36/D37, directly comparable.

Why not a full ViT (TransReID/CLIP-ReID scale, ~86M+ params): this project has 270
identities and ~900 crops total, two to three orders of magnitude less than the
benchmarks those methods were validated on (Market1501: 1501 identities/32k images;
MSMT17: 4101/126k). Fully fine-tuning a model that size on this little data risks
memorizing the 189 train identities rather than generalizing to the 81 held-out
ones. ResNet50 is a deliberate middle point: an order of magnitude more capacity
than OSNet, but not so much that overfitting risk swamps the capacity gain, and it
is the exact backbone the BoT recipe (already validated as a real win in D37) was
itself designed and measured on.

Preserves the agent architecture; only produces a new encoder checkpoint file.
Development-set result, not a paper-ready claim. GPU required, run under .venv-gpu.
"""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
from pytorch_metric_learning import distances, losses, miners
from torchvision.models import resnet50, ResNet50_Weights

from finetune_appearance_wildtrack import collect_crops, split_identities, load_crop_tensor, ROOT
from finetune_appearance_wildtrack_v2 import random_erase

IMAGENET_MEAN = torch.tensor([.485, .456, .406])[None, :, None, None]
IMAGENET_STD = torch.tensor([.229, .224, .225])[None, :, None, None]


class ResNet50ReID(nn.Module):
    """Standard re-ID adaptation of ResNet50: drop the ImageNet head, set the last
    residual stage's stride to 1 (keeps spatial resolution higher going into global
    pooling -- Luo et al.'s "last stride" trick, inapplicable to OSNet's different
    stage design, hence skipped there but used here)."""

    def __init__(self, num_classes: int):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        backbone.layer4[0].conv2.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
                                  backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4)
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = 2048
        self.bnneck = nn.BatchNorm1d(self.feature_dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(self.feature_dim, num_classes, bias=False)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        features = self.stem(x)
        v = self.global_avgpool(features).flatten(1)
        return v

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.embed(x)
        logits = self.classifier(self.bnneck(raw))
        return raw, logits


def pk_batch(by_person, ids, data, mean, std, device, people_per_batch, crops_per_person, cameras, erase_probability):
    chosen_ids = random.sample(ids, min(people_per_batch, len(ids)))
    half = crops_per_person // 2
    per_camera_target = [half, crops_per_person - half]
    images, labels = [], []
    for person in chosen_ids:
        for camera, k in zip(cameras, per_camera_target):
            camera_crops = [c for c in by_person[person] if c.camera == camera]
            picks = random.choices(camera_crops, k=k) if len(camera_crops) < k else random.sample(camera_crops, k)
            for crop in picks:
                array = load_crop_tensor(data / f'images/C{crop.camera}/{crop.frame}.png', crop.bbox)
                array = random_erase(array, erase_probability)
                images.append(array)
                labels.append(person)
    tensor = torch.from_numpy(np.stack(images)).to(device)
    tensor = (tensor - mean) / std
    return tensor, torch.tensor(labels, device=device)


def track_embedding(model, crops, data, mean, std, device, max_crops=8):
    picks = crops if len(crops) <= max_crops else random.sample(crops, max_crops)
    images = [load_crop_tensor(data / f'images/C{c.camera}/{c.frame}.png', c.bbox) for c in picks]
    tensor = (torch.from_numpy(np.stack(images)).to(device) - mean) / std
    with torch.inference_mode():
        v = torch.nn.functional.normalize(model.embed(tensor), dim=1).mean(dim=0)
        v = torch.nn.functional.normalize(v, dim=0)
    return v.cpu().numpy()


def rank1_mrr(model, test_ids, by_person, data, cameras, mean, std, device):
    model.eval()
    query_cam, gallery_cam = cameras
    queries = {p: track_embedding(model, [c for c in by_person[p] if c.camera == query_cam], data, mean, std, device) for p in test_ids}
    gallery = {p: track_embedding(model, [c for c in by_person[p] if c.camera == gallery_cam], data, mean, std, device) for p in test_ids}
    ranks = []
    for person, qv in queries.items():
        scored = sorted(((float(qv @ gallery[g]), g) for g in gallery), key=lambda item: -item[0])
        rank = next(i + 1 for i, (_, g) in enumerate(scored) if g == person)
        ranks.append(rank)
    n = len(ranks)
    return dict(n_queries=n, rank1=sum(r == 1 for r in ranks) / n, rank5=sum(r <= 5 for r in ranks) / n,
               mrr=sum(1 / r for r in ranks) / n, mean_rank=sum(ranks) / n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/wildtrack_full_c1c2')
    parser.add_argument('--device', default='0')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--steps-per-epoch', type=int, default=40)
    parser.add_argument('--people-per-batch', type=int, default=8)
    parser.add_argument('--crops-per-person', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3.5e-4)
    parser.add_argument('--erase-probability', type=float, default=.5)
    parser.add_argument('--label-smoothing', type=float, default=.1)
    parser.add_argument('--min-per-camera', type=int, default=3)
    parser.add_argument('--train-fraction', type=float, default=.7)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-checkpoint', type=Path, default=ROOT / 'weights/resnet50-wildtrack-finetuned.pt')
    parser.add_argument('--output-report', type=Path, default=ROOT / 'results/appearance_finetune_resnet50')
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    started = time.perf_counter()

    cameras = (1, 2)
    device = torch.device('cpu' if args.device == 'cpu' else f'cuda:{args.device}')
    mean, std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    by_person = collect_crops(args.data, cameras)
    train_ids, test_ids = split_identities(by_person, cameras, args.min_per_camera, args.train_fraction, args.seed)
    train_index = {person: index for index, person in enumerate(train_ids)}
    print(f'{len(by_person)} people seen; {len(train_ids)} train identities, {len(test_ids)} test identities', flush=True)

    model = ResNet50ReID(num_classes=len(train_ids)).to(device)

    baseline = rank1_mrr(model, test_ids, by_person, args.data, cameras, mean, std, device)
    print('Baseline (ImageNet pretrained, no re-ID fine-tuning):', json.dumps(baseline), flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    distance = distances.CosineSimilarity()
    miner = miners.TripletMarginMiner(margin=.2, type_of_triplets='semihard', distance=distance)
    triplet_loss_fn = losses.TripletMarginLoss(margin=.2, smooth_loss=True, distance=distance)
    id_loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    def lr_at(epoch):
        if epoch < args.warmup_epochs:
            return args.lr * (epoch + 1) / args.warmup_epochs
        progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return args.lr * .5 * (1 + np.cos(np.pi * progress))

    history = []
    for epoch in range(args.epochs):
        model.train()
        current_lr = lr_at(epoch)
        for group in optimizer.param_groups:
            group['lr'] = current_lr
        epoch_triplet_loss, epoch_id_loss, epoch_triplets = 0., 0., 0
        for step in range(args.steps_per_epoch):
            images, labels = pk_batch(by_person, train_ids, args.data, mean, std, device,
                                      args.people_per_batch, args.crops_per_person, cameras, args.erase_probability)
            optimizer.zero_grad()
            raw, logits = model(images)
            normalized = torch.nn.functional.normalize(raw, dim=1)
            triplets = miner(normalized, labels)
            triplet_loss = triplet_loss_fn(normalized, labels, triplets)
            class_indices = torch.tensor([train_index[int(label)] for label in labels], device=device)
            id_loss = id_loss_fn(logits, class_indices)
            loss = triplet_loss + id_loss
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
    print('Fine-tuned ResNet50 (held-out test identities, never seen in training):', json.dumps(finetuned), flush=True)

    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_checkpoint)
    args.output_report.mkdir(parents=True, exist_ok=True)
    report = dict(
        schema_version=1, note=__doc__.strip(), backbone='resnet50 (ImageNet1K_V2, last-stride=1)',
        params_millions=sum(p.numel() for p in model.parameters()) / 1e6,
        output_checkpoint=str(args.output_checkpoint), cameras=list(cameras),
        people_total=len(by_person), train_identities=len(train_ids), test_identities=len(test_ids),
        epochs=args.epochs, warmup_epochs=args.warmup_epochs, peak_lr=args.lr,
        history=history, baseline_rank1_mrr=baseline, finetuned_rank1_mrr=finetuned,
        elapsed_seconds=time.perf_counter() - started)
    (args.output_report / 'run.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(baseline=baseline, finetuned=finetuned), indent=2))


if __name__ == '__main__':
    main()
