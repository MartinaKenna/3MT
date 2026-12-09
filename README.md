# 3MT

This repository combines two codebases developed by the two authors:
- the `threemt` pipeline below (Francesco Crescenzi): Docker/native services, YOLO+BoT-SORT+OSNet camera services, a FastAPI tuple-center coordination medium, correlation-clustering matcher;
- this project's own architecture (Martina Kenna), documented further down under "3MT: multi-agent tracking prototype": Camera Agents, one Matcher, one Observer, one shared TupleCentre, with simulated and real-data demos.

Both are preserved; neither replaces the other.

## threemt pipeline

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

# 3MT: multi-agent tracking prototype

Latest development: optional OSNet local continuity checks and a second real clip
are documented in [the continuity milestone](docs/continuity_milestone.md).
The baseline stays unchanged. Local ID changes decrease with the experimental
veto, with coverage tradeoffs; cross-camera identification remains unvalidated.

## Start here: real images, tracking, silhouettes and agents

The runnable offline prototype now connects the full data flow: YOLO26n person
detections, one BoT-SORT state per camera, YOLO26n-seg silhouettes, pretrained
OpenGait GaitSet, camera-authored beliefs, one Matcher, one TupleCentre and one
Observer. It preserves the existing architecture and uses no server or distributed
infrastructure. GT labels are read only by the evaluator after inference.

**Integration works; accurate cross-camera identification is not finished.** On
the first real clip, four candidates reached the Matcher and none passed its
threshold. Tracking fragments and impure tracks are visible in the report. This
is not a successful identity-recognition benchmark or a publication-ready result.

From this Desktop project folder, using the already prepared GPU environment:

```powershell
.\.venv-gpu\Scripts\python.exe real_tracking_demo.py
```

The default opens `results/real_tracking/index.html` in a browser. It includes two
camera views, frame playback, local IDs, trails, optional GT boxes, selectable
silhouette sequences, Matcher scores and evaluation diagnostics. The viewer is
self-contained; no web API is needed. Re-run with `--no-open` to skip opening it,
or `--tracking-only` to skip silhouettes and identity inference. `--device cpu`
runs on CPU. A fresh CPU end-to-end run has not been benchmarked.

Each run is preserved under `results/real_tracking/<UTC-run-id>/`:

- `protocol.json`: input settings and source hashes;
- `tracked_frames.json`, `local_tracks.json`: detections, observed track samples,
  real embeddings and local evidence references;
- `evidence/*.npz`: predicted silhouette sequences and timestamps;
- `workspace.json`, `observer/`: beliefs, refinement results, per-camera identity
  views and six persisted coordination stages;
- `evaluation.json`, `run.json`, `index.html`: diagnostics, timings/provenance and UI.

Configuration is in `configs/real_pipeline.json`. The default clip has 32 annotated
instants, two cameras and 15.5 seconds at **2 fps**, not the original 60 fps video.
`--output PATH` requires a new/empty directory and does not overwrite previous runs.
Detection and segmentation caches require matching image and model hashes.

### Prepare another installation

The existing `.venv-gpu` is ready on this machine. For a fresh Python 3.12 CUDA
12.8 environment, the versions exercised here are:

```powershell
python -m venv .venv-real
.\.venv-real\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv-real\Scripts\python.exe -m pip install -r requirements-real-pipeline.txt
.\.venv-real\Scripts\python.exe prepare_tracking_sequence.py
.\.venv-real\Scripts\python.exe prepare_gait_model.py
.\.venv-real\Scripts\python.exe real_tracking_demo.py
```

For CPU, use PyTorch's `/whl/cpu` index instead and add `--device cpu` to the demo.
Package installation requires internet access; a fresh clean environment has not
been independently tested. Existing calibration files are included in the project.
The preparation scripts download public WILDTRACK members and the hash-pinned
OpenGait checkpoint. YOLO weights download on first use if absent. Subsequent runs
are local. `requirements-tracking.txt` is just the `lap` addition for an existing
YOLO environment; it is not a complete install specification.

### Test

```powershell
$env:YOLO_CONFIG_DIR = Join-Path $PWD '.yolo'
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests -v
```

Real-adapter tests use CPU and fixed fixtures, without downloads. The checkpoint
test is skipped when weights are absent. The architecture tests below need only
the standard library. See `docs/development_status.md`, `docs/gait_integration.md`
and the dated D02 entry in `docs/research_log.md` for measured results and limits.


## Lightweight simulated coordination

The project now includes Camera Agents, one Matcher Agent, one Observer Agent and
one shared in-memory Tuple Centre. Cameras independently form beliefs, request
refinement for ambiguous track pairs, consume Matcher responses and publish their
own provisional identity views. The Observer saves their artifacts to local JSON.

Run from this Desktop project directory with Python 3.10+ (standard library only):

```powershell
python demos/pipeline_demo.py
```

This opens an offline browser replay. Use **Next**, **Play** or **Final result**,
click a track for its evidence, and select which camera's identity view to inspect.
The default run has six synthetic tracks: one clear match, one ambiguous pair
accepted after refinement and one rejected pair. Expected: two Matcher calls,
four provisional identity groups, two groups containing cross-camera links.
The local IDs differ across cameras; no WILDTRACK person ID is used.

Everything in this coordination demo is simulated, including embeddings and
Matcher scores. It validates software behavior, not recognition performance.
The separate real pipeline below uses actual predictions and learned gait embeddings.

Try an intentional conflict, or edit the small JSON example:

```powershell
python demos/pipeline_demo.py --scenario examples/conflicting_matches.json
python demos/pipeline_demo.py --scenario examples/coordination.json --matcher-acceptance 0.99
python demos/pipeline_demo.py --no-open
Start-Process .\results\pipeline\index.html
```

In the conflict example, two simultaneous tracks in one camera both receive
positive Matcher scores for one track in the other camera. The entire inconsistent
component remains unlinked, with explicit conflict records. No arbitrary winner
is selected. This is a conservative policy, not a solution to visual occlusion.

Every run gets a new `results/pipeline/<UTC-run-id>/` directory containing:

- `index.html`: self-contained replay, usable offline without a server;
- `index.json` and `snapshot-*.json`: Observer history, including author-specific
  beliefs, requests, results and provisional identity views;
- `run.json`: thresholds, mock configuration, counts, source hashes and checks.

`results/pipeline/index.html` is a convenient copy of the latest generated report.
`--output PATH` requires an empty directory and preserves earlier runs. The Observer
uses atomic file replacement, but it is not a full process-recovery mechanism.

Tests for this milestone need no model, GPU or third-party Python package:

```powershell
python -m unittest discover -s tests -p test_track_pipeline.py -v
```

The full historical suite also includes optional ML experiment tests. With the
existing local GPU environment, run:

```powershell
$env:YOLO_CONFIG_DIR = Join-Path $PWD '.yolo'
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests -v
```

See [architecture, assumptions and module responsibilities](docs/coordination_milestone.md)
and [development status](docs/development_status.md). The real pipeline now connects BoT-SORT, predicted silhouettes and pretrained GaitSet. Do not assign shared identities
to real detections using the synthetic embeddings in this demo.

## Earlier milestones and experiment entry points

### Historical experiment: multi-frame failure analysis

The exploratory study covers 12 evenly spaced instants in cameras 1 and 2
(24 images), with model/resolution ablations, statistics and reviewed crops.
This first study preceded the later CrowdHuman fine-tuning experiments recorded in
`docs/research_log.md`. Open its generated report:

```powershell
Start-Process .\results\failure_analysis\index.html
```

See `docs/detection_failure_analysis.md` for the protocol, limitations, research
sources and reproduction commands. Audit annotation coverage before training:
some people outside the WILDTRACK detection area are not annotated.

A small Python exercise for inspecting one real WILDTRACK instant. It reads
original ground-truth annotations and displays the corresponding images from
cameras 1 and 2. Python 3.10+ and the standard library are sufficient for the annotation and
simulation demos. The optional real YOLO demo uses a dedicated Python 3.12
virtual environment with the dependencies documented below.

## Run

Open a terminal in this project directory:

```powershell
python demo.py
python demos/visualize.py
python demos/visualize.py --person 122
python -m unittest discover -s tests -v
```

On Windows, use `py` instead of `python` if that is your Python launcher.
The visualization opens a self-contained local SVG in your default browser.
It fits the browser viewport automatically, preserving image proportions.
No server, internet connection, JavaScript, GPU or extra packages are required.
If the browser retains an earlier zoom setting, press Ctrl+0 once.

- Green boxes: people annotated in both selected views.
- Amber boxes: people annotated in one selected view only.
- IDs are supplied by the dataset. Colors do not represent confidence scores.
- `--person 122` isolates one person without changing the total visibility counts.
- `--no-open` generates the file without opening the browser.
- `--output path.svg` selects the output file.

Files are generated in `results/`. Open or drag an SVG into your browser if it
does not open automatically. At very small window sizes labels shrink to keep
both images visible; use a larger window or the person filter to inspect details.
Crowded scenes can have overlapping labels.

```powershell
python demo.py --cameras 2 3
python demo.py --annotations "C:\path\annotations_positions\00000005.json"
python demos/visualize.py --cameras 1 2 --no-open
```

The annotation sample includes all seven views, but only the first-frame images
for cameras 1 and 2 are bundled. Visualizing other cameras or frames requires
their original PNG files under `data/images/C<camera>/<frame>.png`.

## Expected results

Frame `00000000` contains 38 people and 266 view records (38 x 7). Under our
geometric visibility rule, camera 1 contains 33 visible people, camera 2 contains
27, and 27 are shared. These are annotation counts, not automatic detections.
The full visualization draws 60 boxes: 54 green and 6 amber.

## Data model and flow

`Observation` stores `frame_id`, `person_id`, `camera_id` and the original bounding
box `(xmin, ymin, xmax, ymax)`. A single observation is not a track over time.

The JSON fields mean:

- `personID`: the reference identity assigned by the dataset annotators.
- `viewNum`: camera index 0-6, displayed as camera 1-7 in this project.
- `xmin`, `ymin`, `xmax`, `ymax`: bounding-box pixel coordinates.
- `positionID`: a ground-plane grid position, not a person identity; unused here.

Flow: JSON -> observations -> per-camera visibility -> reference-ID intersection
-> console summary or annotated images. The inspection scripts do not exchange agent messages; see the coordination demo below.

## Files and responsibilities

```text
models.py                  Observation dataclass and geometric intersection
annotations.py             JSON parsing, validation and visibility filtering
demo.py                    Console summary and command-line configuration
demos/visualize.py               Responsive SVG generation and browser opening
data/00000000.json         Original annotation sample
data/images/C1/, C2/       Original images for the same instant
data/SOURCE.md             Provenance and source information
tests/                     Parsing and visualization tests
docs/project-report.pdf    Original 3MT specification
results/                   Generated visualizations (ignored by Git)
setup-git.ps1              Optional local remote configuration; never pushes
AGENTS.md                  Persistent project instructions
```

## Report interpretation and current scope

The supplied report, *3MT: Multi-Agent Multi-Camera Multi-Target Tracking*,
Crescenzi and Kenna, July 22, 2026, pp. 1-2, describes Camera Agents that process
local tracks, share embeddings and form decentralized identity beliefs; a shared
Tuple Centre; one Matcher per workspace to refine uncertain candidates; and an
Observer to persist observations and beliefs.

The report proposes MTMMC. The user selected WILDTRACK and narrowed the first
step to understanding real annotations and viewing two corresponding images.
Two minimal Camera Agents and an in-memory Tuple Centre now publish observations.
Synthetic embedding comparison and camera-authored beliefs are available in a separate demo.
Real single-image YOLO person detection and a geometric reference comparison
are now available. Real cross-camera recognition, tracking, silhouettes, learned
identity embeddings, databases and full tracking metrics are not implemented.

## Explicit assumptions

- Use one instant and cameras 1 and 2 by default.
- Preserve the filename as the frame identifier without converting it to seconds.
- Count a person as visible if their box intersects the image with positive area.
  Degenerate boxes (including all -1), and boxes entirely outside the image, are
  excluded. Partially intersecting boxes are included. This does not measure occlusion.
- Preserve original coordinates in the model; clip only the displayed rectangles.
- The viewer expects original 1920 x 1080 PNG images. The console demo allows
  `--width` and `--height` to change its visibility bounds.
- Ignore unused JSON fields; reject missing required fields, wrong types,
  duplicate person IDs and invalid or repeated camera indices.
- Use reference identities for inspection and future evaluation only, never as
  inputs that reveal the answer to a future matching algorithm.

## Feasibility and next milestone

WILDTRACK offers seven synchronized cameras with overlapping fields of view.
One instant is enough to inspect the format; identity continuity requires multiple
instants. EPFL documents 400 annotated instants at 2 fps, extracted images at
10 fps, and source video acquired at 60 fps. Do not assume the annotated frames
alone are sufficient for gait recognition: sequence availability, quality and
length must be checked before implementing that component.

The original synthetic matching demo exercises mocked embeddings and local identity
beliefs. The complete `demos/pipeline_demo.py` now routes ambiguous tracks to a mocked
Matcher and persists camera identity views. Success on this small dataset would not by itself establish
robustness on larger camera networks or different environments.

## Git and language policy

The canonical project directory is on the user's Desktop. Origin points to:
https://gitlab.com/MartinaKenna/multi-agent-multi-camera-multi-target-tracking.git

Pushes are forbidden by the user and origin has `disabled://push-forbidden` as
its push URL. No automatic commits are permitted. The repository was initialized
locally, not cloned; remote history has not been inspected or integrated.
Preserve remote history when authenticated access becomes available.

All project code, comments, messages, documentation and visualizations must be
in English. Conversation with the user remains in Italian.

Dataset documentation: https://www.epfl.ch/labs/cvlab/data/data-wildtrack/


## Third small step: publish observations through Camera Agents

```powershell
python demos/coordination_demo.py
```

Expected result: CameraAgent 1 publishes 33 observations, CameraAgent 2 publishes
27, and the shared TupleCentre contains 60. The demo prints one example per camera.
The original `demo.py` and `demos/visualize.py` still inspect ground-truth annotations.

### What the agents actually receive

There are no physical cameras and no image processing in this step. One dataset
instant has a different image for each camera. The replay harness reads the
bounding boxes already supplied in the annotation JSON and passes each agent
only its camera ID, frame ID and bounding box. Images are used by the viewer,
not by the agents. This simulates the output of a future detector, not detection
itself. A detector will later obtain boxes from pixels instead of annotations.

- `CameraInput`: one box for one camera at one instant; no reference identity.
- `LocalObservation`: the same information with an ID assigned by the agent.
- `CameraAgent` in `agents.py`: receives its own camera's inputs and publishes.
- `TupleCentre` in `workspace.py`: stores observations and provides snapshots.
- `demos/coordination_demo.py`: adapts the dataset outside the agents and keeps an
  independent reference-label map for evaluation.

A local observation ID identifies an observation within one camera and one frame.
Camera 1 / local ID 1 and camera 2 / local ID 1 need not depict the same person.
The full workspace key is `(camera_id, frame_id, local_observation_id)`.
Local observation IDs must not be confused with the ground-truth IDs shown in
the existing image viewer or with persistent track IDs.

### Assumptions for this increment

Run one process sequentially, with one agent per camera and an in-memory workspace.
Local IDs start at 1 for each frame and camera, following bounding-box order in
the replay harness rather than reference-ID order. Each receive call represents
a new observation; it does not deduplicate repeated detections or track a person
across frames. The workspace rejects duplicate keys instead of overwriting data.
It does not infer identities, persist data, schedule agents or implement a full
reactive tuple-centre language. Matcher and Observer agents remain future steps.


## Fourth small step: a camera proposes an identity belief

```powershell
python demos/matching_demo.py
python demos/matching_demo.py --threshold 0.99
```

This separate experiment uses **three entirely synthetic observations** and
hand-written embeddings. It does not use WILDTRACK images or reference IDs.

| Observation | Camera | Embedding |
| --- | --- | --- |
| A | 1 | (1.0, 0.0, 0.0) |
| B | 2 | (0.98, 0.2, 0.0) |
| C | 2 | (0.0, 1.0, 0.0) |

Both cameras publish first. Camera 1 then inspects camera 2's same-frame
observations and computes cosine similarity. A/B scores approximately 0.9798;
A/C scores 0.0. At the default threshold of 0.9, only A/B produces a belief.
At 0.99 neither does. Scores are not calibrated probabilities: 0.9798 must not
be interpreted as a 97.98% probability of a correct identity match.

A belief contains its author camera, the two observation keys and the similarity
score. The author keeps the belief locally and publishes it to the TupleCentre.
The workspace stores artifacts; it does not decide matches. Camera 2 has the
same comparison capability, but only camera 1 compares in this small demo.
If both cameras compare, their beliefs retain separate authorship.

### Added modules and behavior

- `config.py`: validated `MatchingConfig.acceptance_threshold`, configurable from CLI.
- `similarity.py`: cosine similarity with finite, non-empty, non-zero, equal-length
  vectors. No numerical dependency is required for this small experiment.
- `CameraInput` and `LocalObservation`: optional embedding; defaults to `None`
  for the existing WILDTRACK replay, which does not invent image features.
- `IdentityBelief`: a proposed association, not a resolved global identity.
- `CameraAgent.compare_observations()`: explicitly invoked after publication.
- `TupleCentre.inspect_beliefs()`: a snapshot of the published beliefs.

### Assumptions and limits

Compare different cameras only, with exactly equal frame IDs. All cameras in
this tiny workspace are treated as neighbors. Missing embeddings are skipped;
invalid embeddings raise an error, and dimension mismatches fail comparison.
A score **at or above** the threshold creates a belief. Below-threshold scores
produce no artifact; they are not recorded as proof that two people differ.
Repeated comparisons do not duplicate an existing belief from the same author.
Observations and beliefs are immutable; belief revisions are not supported yet.

The demo deliberately sets up one similar pair. It tests coordination, not real
recognition accuracy. These are still frame-local observations, not temporal
tracks. Multiple accepted candidates, conflicts, one-to-one assignment, identity
merging, Matcher/Observer agents and persistence remain outside this increment.


## Fifth small step: real YOLO person detection

Run from the project directory with the prepared environment:

```powershell
.\.venv\Scripts\python.exe detection_demo.py
```

This runs pretrained YOLO26 nano on the two original images, then opens
`results/detection/index.html`. To inspect the already generated report without
running inference again, open that HTML file directly in your browser.

The page fits the window, shows cameras side by side on wide screens and stacks
them on narrow screens. Its four layer controls work offline, without JavaScript:
**Overlay**, **YOLO only**, **Annotations only**, **Original images**.

- Dashed boxes and `GT` labels come from WILDTRACK annotations.
- Solid boxes and `P` labels come from YOLO; their numbers are detection IDs
  local to one image, not track IDs or global identities.
- Scores next to `P` labels are YOLO confidence values, not calibrated identity probabilities.
- Green: matched reference. Pink: reference with no matching prediction.
- Amber: matched prediction. Purple: prediction with no matching reference.
- Expand each camera's details to see unmatched IDs and paired-box IoUs.

The real input flow is now:

```text
Image -> PersonDetector -> CameraInput -> CameraAgent -> TupleCentre
                           (no dataset personID, no identity embedding)
```

The detector sees pixels, not annotations. Reference labels are used separately
for evaluation and visualization. Fractional detector coordinates are preserved.
The workspace contains real detections, with no identity beliefs in this demo.

### Configuration

```powershell
.\.venv\Scripts\python.exe detection_demo.py --conf 0.15 --imgsz 1920 --output-dir results/detection_trial
.\.venv\Scripts\python.exe detection_demo.py --eval-iou 0.4 --no-open
```

Defaults: `--model yolo26n.pt`, `--conf 0.25`, `--imgsz 1280`, `--device cpu`,
`--eval-iou 0.5`. The image size must be a positive multiple of 32. The 1280
starting point is an implementation choice for this crowded scene, not a report
requirement. Ultralytics resizes/pads internally and returns original-image box
coordinates. Only the model's `person` class is requested. No training is done.

The device has an NVIDIA RTX 3050 Laptop GPU with 6 GB. This initial two-image
experiment used a CPU PyTorch build in `.venv`. Later experiments configured CUDA
in the separate `.venv-gpu` environment. The coordination demo needs neither.

### What the comparison means

Evaluation clips predictions and reference boxes to the image and excludes
non-visible reference boxes. It processes predictions by descending confidence,
matching each to the still-unmatched reference with highest IoU if it reaches
`--eval-iou`. Each reference and prediction can be paired at most once. This is
a simple confidence-ordered greedy comparison, not an optimal assignment or
an official WILDTRACK evaluation protocol.

IoU is intersection area divided by union area. The evaluation threshold is
separate from the model confidence threshold and any detector postprocessing.
Precision = matched / predicted; recall = matched / visible reference count.
Undefined ratios are shown as `n/a`. A low-overlap pair can create both a missed
reference and an unmatched prediction. Occlusion, annotation coverage and box
conventions require visual inspection; an unmatched prediction is not necessarily
a nonexistent person. Results on two images are debugging results, not mAP or
tracking benchmark scores. Do not tune on these images and claim generalization.

First verified run (confidence 0.25, image size 1280, evaluation IoU 0.5):

| Camera | References | YOLO | Matched | Missed GT | Unmatched YOLO |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 33 | 27 | 15 | 18 | 12 |
| 2 | 27 | 18 | 14 | 13 | 4 |

All 45 detections are published to the shared workspace. No matching across
cameras or tracking across frames takes place.

### Files and reproducibility

- `detector.py`: optional Ultralytics adapter and detector configuration.
- `evaluation.py`: pure-Python IoU and one-to-one box evaluation.
- `detection_view.py`: self-contained responsive HTML with inline SVG overlays.
- `detection_demo.py`: inference, camera publication, evaluation and report.
- `results/detection/detections.json`: boxes, confidences, evaluation pairs,
  per-image timing, model settings, package versions and file hashes.
- `weights/yolo26n.pt`: downloaded from official Ultralytics release assets.
- `.yolo/`: local Ultralytics settings. Both settings and weights are Git-ignored.

The first run downloads weights if missing; later inference uses local files.
The HTML embeds the source images, needs no server and makes no network requests.
Running with the same output directory replaces that directory's report and JSON;
use `--output-dir` to preserve experiments.

To recreate the CPU environment with Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-detection.txt
```

`requirements-detection.txt` pins the core tested versions.
`requirements-detection-lock.txt` records all installed versions; reproduce the
full environment with `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-detection-lock.txt`.
Existing annotation and simulation demos still run without these ML dependencies.
Unit tests do not download or run model weights:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Official model and prediction documentation:
https://docs.ultralytics.com/models/yolo26/
https://docs.ultralytics.com/modes/predict/

# Ground-plane projection experiment

The GPU crowd-detector training pilot is documented in
[the fixed experiment protocol](docs/crowd_pilot_protocol.md). It uses the separate
`.venv-gpu` environment and writes checkpoints, predictions and comparisons to
`results/crowd_training`. These are pilot results, not an official CrowdHuman benchmark.

For the experiment history, scientific rationale, negative results and decisions,
see the [research and decision log](docs/research_log.md). Update it with each meaningful experiment.

The follow-up pose comparison is available with
`.\.venv\Scripts\python.exe pose_experiment.py` and
`Start-Process .\results\pose\index.html`. See
[pose experiment results](docs/pose_experiment.md): naive ankle projection performed
worse than box bottoms on this sample. The original detector remains unchanged.

Inspect two camera views beside a shared metric map, using the existing cached YOLO
detections. This is an experimental geometry diagnostic, without identity inference.

```powershell
.\.venv\Scripts\python.exe geometry_demo.py --all
Start-Process .\results\geometry\index.html
```

The report has 12 selectable instants, reference-point and detector layers, border
exclusions, and conditional localization statistics. See
[geometry experiment notes](docs/geometry_experiment.md) for assumptions, recorded
results and calibration setup. Run `download_calibration.py` only if the calibration
files are missing. Run tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
