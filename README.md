# 3MT

Settings live in one file per dataset (`.env.mtmmc`, `.env.wildtrack`, `.env.epfl`); copy the one you want to `.env`.
Each train camera's last 20% is held out: YOLO and OSNet validate on it, and the calibrations are fitted on it.

```bash
scripts/run_all.sh --train --calibrate   # train, calibrate, run on TEST_DIR, evaluate
scripts/run_all.sh                       # reuse models and calibrations
scripts/run_native.sh                    # same, without docker
python scripts/evaluate.py "$TEST_DIR" output --eval-fps "$EVAL_FPS"
```

Key settings: `MATCHER` (1 on, 0 off), `EVAL_FPS` (1 MTMMC, 2 Wildtrack, 1 EPFL), `INDEX_TOP_K`, `USE_GT`.

## Data

```bash
# MTMMC: 16 cameras of s01, split in half
cp .env.mtmmc .env
python scripts/convert_mtmmc.py <scene dir> data/mtmmc16_common
python scripts/to_yolo.py data/mtmmc16_YOLO --train data/mtmmc16_common/train --test data/mtmmc16_common/test

# Wildtrack: first 200 s, undistorted, 10 fps; last 30 s for test
cp .env.wildtrack .env
python scripts/convert_wildtrack.py <video dir> <Wildtrack dir> data/wildtrack10
python scripts/to_yolo.py data/wildtrack10_YOLO --train data/wildtrack10/tune --test data/wildtrack10/test --stride 5

# EPFL: lab6p, passageway1, terrace1; boxes projected from the ground-plane gt; last 15% for test
cp .env.epfl .env
python scripts/convert_epfl.py <EPFL dir> data/epfl25
python scripts/to_yolo.py data/epfl25_YOLO --train data/epfl25/{lab6p,passageway1,terrace1}/tune --test data/epfl25/{lab6p,passageway1,terrace1}/test --stride 25
```
