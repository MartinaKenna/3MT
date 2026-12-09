# GPU crowd-detector pilot protocol

Recorded before comparing results, 2026-09-17. User authorized local GPU training.

Question: does a GT-overlap-preserving neighbor penalty improve crowded pedestrian
detection over the same fine-tuning without that penalty? A third, naive penalty
without the GT allowance isolates whether overlap preservation matters.

## Fixed pilot configuration

- GPU: NVIDIA RTX 3050 Laptop, 6 GB. Separate `.venv-gpu`; existing CPU environment preserved.
- PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128; Ultralytics inherited from `.venv`.
- Initial weights: existing `yolo26n.pt`, pretrained 80-class head retained. Target class
  is person=0; inference uses the one-to-many output plus NMS, consistently for all runs.
- Data: deterministic hash-selected 512 images from official CrowdHuman train archive 1
  and 128 from official validation. The pinned mirror revision and image/annotation
  hashes are saved in `data/crowd_pilot/manifest.json` and split files.
- This is an availability-limited development pilot, not a representative full benchmark.
  No final untouched test split or generalization claim is established. Image IDs do
  not overlap; near-duplicate/source correlation has not been exhaustively audited.
- Six epochs, batch 4, 640px square letterbox, horizontal flip only, AdamW lr=0.0001,
  weight decay 0.0005, AMP float16, gradient clipping at norm 10. No EMA or schedule.
- First seed 17 for baseline, excess and naive variants. Auxiliary coefficient 10,
  chosen as a pilot setting before observing validation results, not optimized.
- No selection of the best epoch on validation: evaluate the final epoch checkpoint.
- Both full and visible boxes receive identical resizing, clipping and flipping.
- Ignore regions: exclude ignored persons as positive targets and remove background
  classification penalty at anchors whose centers fall inside ignored full boxes;
  foreground targets retain supervision. This is a documented pilot implementation,
  not a claim of exact official training semantics.

## Loss implementation

Reuse installed task-aligned assignment and ordinary detection losses. Average
squared excess neighbor coverage over neighbor instances, then positive predictions
per assigned person, then persons and batch images. All valid other visible boxes
are neighbors in this first implementation. No inference branch or output changes.
Naive ablation removes the GT coverage allowance. Both variants retain normal regression.

## Evaluation

Save all person predictions at confidence >=0.05, NMS IoU 0.7, max 300.
Fixed-threshold diagnostics use confidence >=0.25, image-clipped GT, one-to-one greedy
matching at IoU 0.5. Unmatched predictions with intersection/prediction-area >0.5
against ignore regions are excluded. Report recall, precision, duplicates, missed
people, and recovery of both members of GT pairs overlapping at IoU >=0.1.
Report 101-point AP50 from cached candidates (confidence floor 0.05), explicitly as
a diagnostic, not official CrowdHuman AP/MR/JI. Bootstrap recall differences by image
for exploratory intervals, recognizing source correlation and one-seed limitations.

Implementation smoke/unit tests do not establish effectiveness. Small pilot gains
must be followed by multiple seeds, larger/full splits, official evaluation, stronger
baselines and a completed novelty review before any paper claim. A negative result
must be retained and must not trigger repeated validation tuning presented as testing.

## Reproduction

### Declared development follow-up after first comparison

The first lambda=10 run reduced fixed-threshold recall while improving precision.
One additional excess-loss run at lambda=1 was planned, keeping all other settings
unchanged, to test penalty strength. This is an adaptive development ablation using
the same validation sample, not an independent confirmation or a new test set.
Retain all variants, including failures; do not report the best as an unbiased result.
Command: `crowd_training.py --mode excess --weight 1 --name excess_w1_seed17`.

**Status (2026-09-17): deferred, not run.** A training-free diagnostic
(`analyze_assignment_gap.py`, see research log E07) showed the excess-intrusion loss's
pair-recall shortfall is partly explained upstream, at assignment time, before this
regression-stage loss can act. Pursued a `votal_seed17` pilot run (assignment-stage
visible-ownership assigner, see E07) with the same six-epoch/512-image budget instead
of a lambda sweep on the regression-stage loss alone. The lambda=1 run remains a
reasonable follow-up if `votal` and `excess` are later combined.

```powershell
.\.venv\Scripts\python.exe prepare_crowd_pilot.py
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-gpu\Scripts\python.exe crowd_training.py --mode baseline
.\.venv-gpu\Scripts\python.exe crowd_training.py --mode excess
.\.venv-gpu\Scripts\python.exe crowd_training.py --mode naive
.\.venv-gpu\Scripts\python.exe evaluate_crowd_pilot.py
Start-Process .\results\crowd_training\index.html
```

Data is for local non-commercial research under CrowdHuman terms; do not redistribute
images with a public submission. The environment inherits existing project dependencies
via `.venv-gpu/Lib/site-packages/project_dependencies.pth`; recreate that local path or
install a complete frozen environment when moving machines. No paid/cloud compute used.
