import os
from typing import Optional

import lightning as pl
from torch.utils.data import DataLoader

from datasets.multiviewx_dataset import MultiviewX
from datasets.wildtrack_dataset import Wildtrack
from datasets.pedestrian_dataset import PedestrianDataset
from datasets.sampler import TemporalSampler


class PedestrianDataModule(pl.LightningDataModule):
    def __init__(
            self,
            data_dir: str = "../data/MultiviewX",
            batch_size: int = 2,
            num_workers: int = 4,
            resolution=None,
            bounds=None,
            accumulate_grad_batches=8,
            num_cam: int = 7,
            cameras=None,
            train_frame_range=None,
            val_frame_range=None,
            test_frame_range=None,
    ):
        """num_cam/train_frame_range/val_frame_range/test_frame_range: local
        additions, not upstream. num_cam restricts WILDTRACK to its first N
        cameras (see wildtrack_dataset.Wildtrack). The frame-range overrides
        replace the stock 90/10 is_train split -- stock 'validate' reuses the
        same frames as 'test', so checkpoint selection would otherwise be
        monitoring the held-out test set itself; passing explicit disjoint
        ranges (this project's docs/research_log.md D14/D15 convention: train
        0-1615, val 1620-1795, test 1800-1995) keeps the final test honest.
        None preserves each stage's original stock behavior."""
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.resolution = resolution
        self.bounds = bounds
        self.accumulate_grad_batches = accumulate_grad_batches
        self.dataset = os.path.basename(self.data_dir)
        self.num_cam = num_cam
        self.cameras = cameras  # local addition: explicit 1-indexed camera subset, overrides num_cam when set
        self.train_frame_range = train_frame_range
        self.val_frame_range = val_frame_range
        self.test_frame_range = test_frame_range

        self.data_predict = None
        self.data_test = None
        self.data_val = None
        self.data_train = None

    def setup(self, stage: Optional[str] = None):
        if 'wildtrack' in self.dataset.lower():
            base = Wildtrack(self.data_dir, num_cam=self.num_cam, cameras=self.cameras)
        elif 'multiviewx' in self.dataset.lower():
            base = MultiviewX(self.data_dir)
        else:
            raise ValueError(f'Unknown dataset name {self.dataset}')

        if stage == 'fit':
            self.data_train = PedestrianDataset(
                base,
                is_train=True,
                resolution=self.resolution,
                bounds=self.bounds,
                frame_range=self.train_frame_range,
            )
        if stage == 'fit' or stage == 'validate':
            self.data_val = PedestrianDataset(
                base,
                is_train=False,
                resolution=self.resolution,
                bounds=self.bounds,
                frame_range=self.val_frame_range,
            )
        if stage == 'test':
            self.data_test = PedestrianDataset(
                base,
                is_train=False,
                resolution=self.resolution,
                bounds=self.bounds,
                frame_range=self.test_frame_range,
            )
        if stage == 'predict':
            self.data_predict = PedestrianDataset(
                base,
                is_train=False,
                resolution=self.resolution,
                bounds=self.bounds,
            )

    def train_dataloader(self):
        return DataLoader(
            self.data_train,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            sampler=TemporalSampler(self.data_train, batch_size=self.batch_size,
                                    accumulate_grad_batches=self.accumulate_grad_batches),
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.data_val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            sampler=TemporalSampler(self.data_val, batch_size=self.batch_size,
                                    accumulate_grad_batches=self.accumulate_grad_batches),
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.data_test,
            batch_size=1,
            # Local change, not upstream: hardcoded 1 hit the same Windows
            # DataLoader shared-memory-mapping issue as train/val (see
            # tracktacular_camera_count_eval.py's num_workers=0 comment).
            num_workers=self.num_workers,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.data_predict,
            batch_size=self.batch_size,
            num_workers=self.num_workers
        )
