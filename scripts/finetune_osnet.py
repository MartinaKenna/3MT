"""Fine-tune the OSNet ReID model with optional QAT.

We keep the model in the boxmot wrapper for convenience and consistency with the cameras.
This can make the code awkward at times. We might consider changing it.

To run with correct gcc version:
    `CC=gcc-14 CXX=g++-14 python scripts/finetune_osnet.py data/mtmmc_common/train --qat`
"""

import warnings
warnings.filterwarnings("ignore", message="Cannot find transformers package")
warnings.filterwarnings("ignore", message="Could not identify the device for TensorQuantizer")

import logging
import time
from argparse import ArgumentParser
from pathlib import Path

import cv2
import modelopt.torch.quantization as mtq
import numpy as np
import torch
import tensorrt as trt
import torch.nn.functional as F
from boxmot.reid.core.runtime import ReID as BoxmotReID
from torch.utils.data import DataLoader, Dataset, Sampler
from ultralytics.utils.export.engine import onnx2engine, torch2onnx
from ultralytics.utils.torch_utils import qat_state, restore_qat

from threemt.camera.reid import OSNetReID
from fit_calibration import num_calib_frames
from threemt.camera.source import FrameSource

log = logging.getLogger(__name__)


class ErrorOnlyLogger(trt.ILogger):
    """TensorRT logger that only reports errors."""

    def __init__(self, *args):
        super().__init__()

    def log(self, severity, msg):
        if severity <= trt.ILogger.ERROR:
            log.error("TensorRT: %s", msg)


# Ultralytics and boxmot both create INFO-level loggers, so replace the constructor
trt.Logger = ErrorOnlyLogger

MIN_AMAX = 1e-3  # avoid underfow
MAX_BATCH = 64  # the engine accepts 1 to MAX_BATCH crops, and is tuned for MAX_BATCH / 2
MIN_SIZE = 16  # Drop small boxes
JITTER = 0.05  # Box edge jitter
TRIPLET_MARGIN = 0.3 # loss = max(0, d(anchor, positive) − d(anchor, negative) + margin)
LABEL_SMOOTHING = 0.1


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("dataset_dirs", type=Path, nargs="+", help="datasets with one camera directory with gt.txt per camera")
    parser.add_argument("--weights", type=Path, default=Path("models/osnet_x0_25_msmt17.pt"))
    parser.add_argument("--model-name", default="osnet_x0_25_mtmmc")
    parser.add_argument("--qat", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--identities", type=int, default=16, help="identities per training batch")
    parser.add_argument("--instances", type=int, default=4, help="crops per identity per training batch")
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--calibration-batches", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


# --- DATA

class CropDataset(Dataset):
    """Torch dataset: yields a sample given an index."""

    def __init__(self, camera_dirs, stride, split, input_shape):
        self.input_shape = input_shape
        self.train = split == "train"
        # (frame path, camera index, box, person id)
        self.items = []

        for camera, camera_dir in enumerate(camera_dirs):
            source = FrameSource(camera_dir)

            # Split each camera: the held-out frames are val, the others train
            # Both sample the multiples of the stride, so that a sparse gt is sampled in both
            first_val = source.num_frames - num_calib_frames(source.num_frames)
            height, width = cv2.imread(str(camera_dir / "frames" / "000000.jpg")).shape[:2]
            frames = [idx for idx in range(0, source.num_frames, stride) if (idx < first_val) == self.train]

            # One item per ground-truth box
            for idx in frames:
                path = camera_dir / "frames" / f"{idx:06d}.jpg"
                for person_id, (x1, y1, x2, y2) in source.gt[idx]:
                    box = (max(x1, 0), max(y1, 0), min(x2, width), min(y2, height))
                    if box[2] - box[0] >= MIN_SIZE and box[3] - box[1] >= MIN_SIZE:
                        self.items.append((path, camera, box, person_id))

        # Person ids become consecutive labels for the classifier
        self.person_ids = sorted({item[3] for item in self.items})
        self.labels = [self.person_ids.index(item[3]) for item in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, camera, (x1, y1, x2, y2), _ = self.items[i]
        frame = cv2.imread(str(path))

        # Train only augmentation: crop jitter
        if self.train:
            w, h = x2 - x1, y2 - y1
            dx1, dx2, dy1, dy2 = np.random.uniform(-JITTER, JITTER, 4)
            x1, x2, y1, y2 = x1 + dx1 * w, x2 + dx2 * w, y1 + dy1 * h, y2 + dy2 * h

        # Crop box and resize
        height, width = frame.shape[:2]
        crop = frame[max(int(y1), 0):min(int(y2), height), max(int(x1), 0):min(int(x2), width)]
        crop = cv2.resize(crop, (self.input_shape[1], self.input_shape[0]))

        # Train only augmentation: flipping
        if self.train and np.random.rand() < 0.5:
            crop = crop[:, ::-1]

        return torch.from_numpy(crop.copy()), self.labels[i], camera


class IdentitySampler(Sampler):
    """Yields triplets for the triplet loss by sampling the dataset"""

    def __init__(self, labels, identities, instances, num_batches):
        # by_label[l] holds the dataset indices of all the crops of identity l
        self.by_label = [np.flatnonzero(np.array(labels) == label) for label in range(max(labels) + 1)]
        self.identities, self.instances, self.num_batches = identities, instances, num_batches

    def __len__(self):
        return self.num_batches * self.identities * self.instances

    def __iter__(self):
        for _ in range(self.num_batches):
            for label in np.random.choice(len(self.by_label), self.identities, replace=False):
                yield from np.random.choice(self.by_label[label], self.instances)


def to_input(crops, backend):
    """Cast raw image crops to tensor expected by the model.

    Args:
        corps: image crops
        backend: boxmot wrapper around loaded ReID model
    """
    batch = crops.to(backend.device) # gpu
    batch = batch.permute(0, 3, 1, 2) # channel first
    batch = batch.flip(1) # brg
    batch = batch.float() / 255 # to 0-1
    batch = (batch - backend.mean_array) / backend.std_array # standardize
    batch = batch.contiguous() # TensorRT expects a contiguous tensor in memory
    return batch


# --- EVALUATION

@torch.no_grad()
def evaluate(embed, backend, loader):
    """Cross-camera rank-1 and mAP

    embed is a function that maps a prepared batch to its features
    """
    features, labels, cameras = [], [], []
    for crops, label, camera in loader:
        features.append(F.normalize(embed(to_input(crops, backend))))
        labels.append(label)
        cameras.append(camera)
    features, labels, cameras = torch.cat(features), torch.cat(labels).to(backend.device), torch.cat(cameras).to(backend.device)
    similarity = features @ features.T
    rank1, average_precisions = [], []
    for q in range(len(features)):
        gallery = cameras != cameras[q]
        hits = (labels == labels[q])[gallery][similarity[q][gallery].argsort(descending=True)].float()
        if hits.sum() == 0:
            continue
        rank1.append(hits[0].item())
        average_precisions.append(((hits.cumsum(0) / torch.arange(1, len(hits) + 1, device=hits.device)) * hits).sum().item() / hits.sum().item())
    return np.mean(rank1), np.mean(average_precisions)


# --- TRAINING

def triplet_loss(features, labels):
    """Triplet loss on cosine distance of the features.

    Focus on hardest positives and negatives to maximize learning.
    """
    distance = 1 - features @ features.T
    same = labels[:, None] == labels[None, :]
    # Farthest same person crop per anchor
    hardest_positive = distance.masked_fill(~same, -1).max(1).values
    # Closest different person crop per anchor
    hardest_negative = distance.masked_fill(same, 2).min(1).values
    return F.relu(hardest_positive - hardest_negative + TRIPLET_MARGIN).mean()


def calibrate(model, backend, loader, batches):
    """Insert fake quantization. Calibrate the ranges from training batches."""
    def forward_loop(m):
        for (crops, _, _), _ in zip(loader, range(batches)):
            m(to_input(crops, backend))

    # Keep depthwise convs in float to preserve fidelity to non-quantized model
    # TODO: Find a way to quantize the entire model wihtout sacrificing accuracy
    depthwise = tuple(f"{name}." for name, m in model.named_modules() if isinstance(m, torch.nn.Conv2d) and m.groups > 1)
    model.eval()
    with torch.no_grad():
        model = mtq.quantize(model, mtq.INT8_DEFAULT_CFG, forward_loop)
    mtq.disable_quantizer(model, lambda name: name.startswith("classifier") or name.startswith(depthwise))
    return model


def save(model, path):
    """Save the float weights in the boxmot format.

    Save quantization state for a QAT model.
    """
    state_dict = {k: v for k, v in model.state_dict().items() if "quantizer" not in k and not k.startswith("classifier")}
    torch.save({"state_dict": state_dict, **(qat_state(model) or {})}, path)


def export_engine(weights):
    """Export QAT checkpoint to TensorRT engine."""
    # boxmot loads the weights, then we add the fake-quantization saved in the checkpoint
    backend = BoxmotReID(weights=weights, device="cuda:0", half=False).get_backend()
    restore_qat(backend.model, torch.load(weights, map_location="cpu", weights_only=False))
    model = backend.model.cpu().eval()
    for name, buffer in model.named_buffers():
        if name.endswith("_amax"):
            buffer.clamp_(min=MIN_AMAX)
    height, width = backend.input_shape
    shape = (MAX_BATCH // 2, 3, height, width)

    onnx_path = weights.with_suffix(".onnx")
    torch2onnx(
        model,
        torch.zeros(shape),
        onnx_path,
        opset=17,
        input_names=["images"],
        output_names=["output"],
        dynamic={"images": {0: "batch"}, "output": {0: "batch"}},
    )
    return onnx2engine(onnx_path, weights.with_suffix(".engine"), quantize=8, dynamic=True, shape=shape)


if __name__ == "__main__":
    args = parse_args()
    # Configure logs
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    logging.getLogger("modelopt").propagate = False


    camera_dirs = [camera_dir for dataset_dir in args.dataset_dirs for camera_dir in sorted(dataset_dir.iterdir())]
    mode = "QAT" if args.qat else "full precision"
    output_path = Path("models") / f"{args.model_name}{'_qat' if args.qat else ''}.pt"
    log.info("Fine-tuning %s in %s on %d cameras from %s", args.weights, mode, len(camera_dirs), args.dataset_dirs)

    # The boxmot backend gives the model, its device and the preprocessing it expects
    backend = BoxmotReID(weights=args.weights, device="cuda:0", half=False).get_backend()
    model = backend.model
    model.loss = "triplet"

    # Datasets
    train_set = CropDataset(camera_dirs, args.stride, "train", backend.input_shape)
    val_set = CropDataset(camera_dirs, args.stride, "val", backend.input_shape)
    log.info(
        "Train: %d crops of %d identities. Val: %d crops of %d identities.",
        len(train_set), len(train_set.person_ids), len(val_set), len(val_set.person_ids),
    )
    batch_size = args.identities * args.instances
    num_batches = len(train_set) // batch_size
    sampler = IdentitySampler(train_set.labels, args.identities, args.instances, num_batches)
    train_loader = DataLoader(train_set, batch_size=batch_size, sampler=sampler, num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=256, num_workers=args.workers)
    log.info(
        "Batches: %d identities x %d crops = %d crops, %d batches per epoch",
        args.identities, args.instances, batch_size, num_batches,
    )

    # Attach classifier
    model.classifier = torch.nn.Linear(model.feature_dim, len(train_set.person_ids)).to(backend.device)

    # Calibrate model before training
    if args.qat:
        log.info("Calibrating INT8 ranges on %d batches", args.calibration_batches)
        model = calibrate(model, backend, train_loader, args.calibration_batches)

    # Baseline
    model.eval()
    rank1, mean_ap = evaluate(model, backend, val_loader)
    log.info("Before training: rank-1 %.3f, mAP %.3f", rank1, mean_ap)

    # TRAINING ITERATION
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * num_batches)  # lr decays to 0
    best_ap = 0
    for epoch in range(args.epochs):
        start = time.time()

        model.train()
        total_loss = 0
        for crops, labels, _ in train_loader:
            logits, features = model(to_input(crops, backend))
            labels = labels.to(backend.device)
            loss = F.cross_entropy(logits, labels, label_smoothing=LABEL_SMOOTHING) + triplet_loss(F.normalize(features), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        model.eval()
        rank1, mean_ap = evaluate(model, backend, val_loader)
        is_best = mean_ap > best_ap
        log.info(
            "Epoch %d/%d: loss %.3f, rank-1 %.3f, mAP %.3f%s, %.0fs",
            epoch + 1, args.epochs, total_loss / num_batches, rank1, mean_ap, " (best, saved)" if is_best else "", time.time() - start,
        )
        if is_best:
            best_ap = mean_ap
            save(model, output_path)
    log.info("Best weights (mAP %.3f) saved to %s", best_ap, output_path)

    # Export the best QAT checkpoint to an INT8 engine
    if args.qat:
        log.info("Exporting model")
        engine_path = export_engine(output_path)
        log.info("Quantized model exported at %s", engine_path)
        rank1, mean_ap = evaluate(OSNetReID(engine_path).model.forward, backend, val_loader)
        log.info("Quantized engine: rank-1 %.3f, mAP %.3f", rank1, mean_ap)
