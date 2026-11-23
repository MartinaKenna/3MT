# 3MT

## Training and evaluating on MTMMC

Each camera is split in time: the first half is for training, the second half is held out and only the full system sees it.

```bash
# Convert the scene into data/mtmmc_common/train and data/mtmmc_common/test
python scripts/convert_mtmmc.py <path to extracted scene, e.g. s01> data/mtmmc_common

# YOLO format (train/val from the train half, test from the held-out half)
python scripts/mtmmc_to_yolo.py data/mtmmc_common data/mtmmc_YOLO

# Fine-tune the detector and the ReID model with QAT. Each also exports an INT8 TensorRT engine
CC=gcc-14 CXX=g++-14 python scripts/finetune_yolo.py --dataset data/mtmmc_YOLO/data.yaml --model-name yolo_ft_mtmmc --qat
CC=gcc-14 CXX=g++-14 python scripts/finetune_osnet.py data/mtmmc_common/train --qat

# Run the system on the held-out half
scripts/run_all.sh --dataset-dir data/mtmmc_common/test

# Same, but the cameras use the ground truth tracks instead of detecting them
scripts/run_all.sh --dataset-dir data/mtmmc_common/test --gt

# Evaluate run: save results to output/eval.json.
python scripts/evaluate.py data/mtmmc_common/test output --one-fps
```

Models are saved in `models/`.
