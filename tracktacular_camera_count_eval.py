"""Compare TrackTacular's multi-view tracking accuracy (IDF1/MOTA) with this
project's 2-camera scope versus the full 7-camera WILDTRACK configuration the
official checkpoint was trained and published on.

This is new work, not a replay of docs/research_log.md D14/D15: D14/D15 only
ever used 7 cameras. The "num_cam" fork there is a local patch to the vendored
third_party/tracktacular_official code (not upstream TrackTacular), documented
in that code's own comments.

Protocol matches D14/D15 exactly for the 7-camera arm: official wild_mvdet
checkpoint (SHA-256 4edfae77faad128f315c6b9d5706e8b6165a12720b23fb116882734be2ea392c),
chronological train 0-1615 / val 1620-1795 / held-out test 1800-1995 (never
reordered, test never used for checkpoint selection), image encoder frozen,
batch_size=1, accumulate_grad_batches=8, mixed precision, 6GB GPU.

The 2-camera arm is the new comparison: same recipe and same released
checkpoint's image-encoder weights as initialization (loaded non-strict, since
the camera-fusion layer's shape is tied to num_cameras and cannot transfer),
restricted throughout training and testing to WILDTRACK cameras 1-2 only
(matching this project's own real-pipeline scope all session).

Preserves the agent architecture; this script only trains/evaluates a
third-party encoder-tracker, exactly as D14/D15 already did. No gait features
used; ground truth is read only by the official evaluator after inference.
Development-set result, not a paper-ready claim. GPU required, run under
.venv-gpu.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'third_party/tracktacular_official/WorldTrack'))

import lightning as pl  # noqa: E402
from lightning.pytorch.callbacks import ModelCheckpoint  # noqa: E402

from datasets.pedestrian_datamodule import PedestrianDataModule  # noqa: E402
from world_track import WorldTrackModel  # noqa: E402

CHECKPOINT_SHA256 = '4edfae77faad128f315c6b9d5706e8b6165a12720b23fb116882734be2ea392c'
MODEL_KWARGS = dict(
    model_name='mvdet', encoder_name='res18', resolution=(120, 4, 360),
    bounds=(0, 1440, 0, 480, 0, 200), depth=(32, 250, 3250),
    scene_centroid=(0.0, 0.0, 0.0), max_detections=60, conf_threshold=0.5,
    num_classes=1, use_temporal_cache=False, z_sign=1, feat2d_dim=128,
    learning_rate=1e-4,
)
TRAIN_RANGE, VAL_RANGE, TEST_RANGE = range(0, 1616), range(1620, 1796), range(1800, 1996)


def freeze_image_encoder(model: WorldTrackModel) -> int:
    frozen = 0
    for param in model.model.encoder.parameters():
        param.requires_grad_(False)
        frozen += param.numel()
    return frozen


def build_model(num_cameras: int, checkpoint_path: Path) -> WorldTrackModel:
    model = WorldTrackModel(num_cameras=num_cameras, **MODEL_KWARGS)
    state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=False)['state_dict']
    if num_cameras == 7:
        missing, unexpected = model.load_state_dict(state_dict, strict=True).missing_keys, []
    else:
        filtered = {k: v for k, v in state_dict.items() if k not in
                   ('model.cam_compressor.0.weight', 'model.cam_compressor.0.bias')}
        result = model.load_state_dict(filtered, strict=False)
        missing, unexpected = result.missing_keys, result.unexpected_keys
        expected_missing = {'model.cam_compressor.0.weight', 'model.cam_compressor.0.bias'}
        if set(missing) != expected_missing or unexpected:
            raise RuntimeError(f'Unexpected checkpoint load mismatch: missing={missing} unexpected={unexpected}')
    freeze_image_encoder(model)
    return model


def run(cameras: list, data_dir: Path, checkpoint_path: Path, output: Path, epochs: int) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    num_cameras = len(cameras)
    model = build_model(num_cameras, checkpoint_path)
    data = PedestrianDataModule(
        data_dir=str(data_dir), batch_size=1, num_workers=0,  # num_workers>0 hits a Windows
        # PyTorch DataLoader shared-memory-mapping limitation (observed: "Couldn't open
        # shared file mapping", error 1455 / ERROR_COMMITMENT_LIMIT); 0 keeps loading
        # in the main process, which is fine at batch_size=1.
        resolution=list(MODEL_KWARGS['resolution']), bounds=list(MODEL_KWARGS['bounds']),
        accumulate_grad_batches=8, cameras=cameras,
        train_frame_range=TRAIN_RANGE, val_frame_range=VAL_RANGE, test_frame_range=TEST_RANGE,
    )
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(output / 'checkpoints'), monitor='val_center', mode='min',
        save_last=True, save_top_k=1, filename='model-{epoch:02d}-{val_center:.4f}')
    trainer = pl.Trainer(
        accelerator='gpu', devices=1, max_epochs=epochs, accumulate_grad_batches=8,
        gradient_clip_val=0.5, check_val_every_n_epoch=1, log_every_n_steps=5,
        precision='bf16-mixed', default_root_dir=str(output), callbacks=[checkpoint_callback],
        enable_progress_bar=False,
    )
    trainer.fit(model, datamodule=data)
    best_path = checkpoint_callback.best_model_path or checkpoint_callback.last_model_path
    tested = WorldTrackModel.load_from_checkpoint(best_path, **MODEL_KWARGS, num_cameras=num_cameras)
    test_trainer = pl.Trainer(accelerator='gpu', devices=1, precision='bf16-mixed',
                              default_root_dir=str(output), enable_progress_bar=False, logger=False)
    test_results = test_trainer.test(tested, datamodule=data)
    report = dict(
        schema_version=1, note=__doc__.strip(), cameras=cameras, num_cameras=num_cameras,
        base_checkpoint_sha256=CHECKPOINT_SHA256, best_checkpoint=best_path,
        train_range=[TRAIN_RANGE.start, TRAIN_RANGE.stop - 1], val_range=[VAL_RANGE.start, VAL_RANGE.stop - 1],
        test_range=[TEST_RANGE.start, TEST_RANGE.stop - 1], epochs=epochs,
        test_results=test_results[0] if test_results else None, elapsed_seconds=time.perf_counter() - started)
    (output / 'run.json').write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-cameras', type=int, choices=[2, 7],
                        help='Shorthand for the first N cameras (1..N). Mutually exclusive with --cameras.')
    parser.add_argument('--cameras', type=int, nargs='+',
                        help='Explicit 1-indexed WILDTRACK camera numbers, e.g. --cameras 1 3. '
                             'Overrides --num-cameras.')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/wildtrack_tracktacular_dev')
    parser.add_argument('--checkpoint', type=Path,
                        default=Path(r'C:\Users\user\AppData\Local\Temp\tracktacular_checkpoints\wild_mvdet_extracted\wild_mvdet\model-epoch=27-val_loss=8.07-val_center=5.45.ckpt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    if not args.cameras and not args.num_cameras:
        parser.error('Pass either --num-cameras or --cameras')
    cameras = args.cameras if args.cameras else list(range(1, args.num_cameras + 1))
    actual_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if actual_hash != CHECKPOINT_SHA256:
        raise ValueError(f'Checkpoint hash mismatch: expected {CHECKPOINT_SHA256}, got {actual_hash}')
    run(cameras, args.data_dir, args.checkpoint, args.output, args.epochs)


if __name__ == '__main__':
    main()
