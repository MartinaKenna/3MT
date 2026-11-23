# 3MT

## Training and evaluating on MTMMC

Each camera is split in time: the first half is for training, the second half is held out and only the full system sees it.

```bash
# Convert the scene into data/mtmmc_common/train and data/mtmmc_common/test
python scripts/convert_mtmmc.py <path to extracted scene, e.g. s01> data/mtmmc_common

# YOLO format (train/val from the train half, test from the held-out half)
python scripts/mtmmc_to_yolo.py data/mtmmc_common data/mtmmc_YOLO

# Fine-tune YOLO and OSNet with QAT into INT8 TensorRT engines (--train), fit the calibrations
# mapping the OSNet and SOLIDER similarities to belief weights (--calibrate), both on TRAIN_DIR,
# then run the system on TEST_DIR and evaluate it. All paths and settings are in .env,
# used by the services too.
# With USE_GT=1 in .env, the cameras track the ground truth boxes instead of the detections
scripts/run_all.sh --train --calibrate

# Later runs reuse the models and calibrations. Calibrate again after changing .env, USE_GT included
scripts/run_all.sh

# Evaluate the last run again: save results to output/eval.csv
python scripts/evaluate.py data/mtmmc_common/test output --one-fps
```

Models are saved in `models/`.
