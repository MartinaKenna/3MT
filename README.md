# 3MT

This repository combines two independent architectures, kept side by side for comparison rather than merged into one:

| | Architecture 1 | Architecture 2 |
|---|---|---|
| Code | `src/arch1/` (`camera/`, `matcher/`, `tuple_center/`, `models.py`) | `src/arch2/` (`camera/`, `matcher/`, `tuple_center/`), historically named `threemt` |
| Author | Martina Kenna and Francesco Crescenzi (joint project) | Martina Kenna and Francesco Crescenzi (joint project) |
| Design | Camera Agents, one Matcher, one Observer, one shared TupleCentre | Docker/native services: YOLO+BoT-SORT+OSNet camera services, a FastAPI tuple-center, correlation-clustering matcher |

`scripts/` holds both: most scripts (`convert_*.py`, `evaluate.py`, `export_osnet.py`, `finetune_*.py`, `fit_calibration.py`, `gen_cameras_compose.py`, `run_native.sh`, `run_all.sh`, `camera.*.yaml`) belong to Architecture 2's pipeline. Three are this project's own bridging/cloud-run infrastructure: `arch1_bridge.py` feeds Architecture 2's real captured tracks into Architecture 1 for a same-input comparison, and `modal_mtmmc_run.py` / `modal_epfl_retrain.py` run the pipeline on Modal cloud GPUs.

Both architectures are preserved as-is; neither replaces the other. Measured results and their comparison are in `docs/research_log.md` and `docs/paper_results_summary.md`.

## Architecture 2 (arch2) pipeline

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

## Architecture 1 (arch1) bridge

Architecture 1 does not run its own detector or tracker. `arch1_bridge.py` reads Architecture 2's already-produced per-camera tracklets (`tracklets.db`) and OSNet embeddings for a given run, feeds them through `CameraAgent` -> `MatcherAgent` -> `TupleCentre`, and writes a `tuple-store.db` in the same format `evaluate.py` expects, so both architectures are scored with the identical IDF1/MOTA computation on the same input data:

```bash
python scripts/arch1_bridge.py <arch2 output_dir> <arch1 output_dir>
python scripts/evaluate.py <arch1 output_dir> output --eval-fps "$EVAL_FPS"
```

## Results

Measured numbers for all three datasets (default configuration, matcher ablation, Architecture 1 vs. Architecture 2, scale ablation, coverage metric) are logged with their evidence paths in `docs/research_log.md`; a paper-ready summary is in `docs/paper_results_summary.md`. `docs/continuity_milestone.md`, `docs/coordination_milestone.md` and `docs/development_status.md` record earlier development milestones. `docs/project-report.pdf` is the original project specification.

## Git and language policy

Pushes to the remote are forbidden; origin's push URL is disabled. No automatic commits are permitted. All project code, comments, messages, documentation and visualizations must be in English.
