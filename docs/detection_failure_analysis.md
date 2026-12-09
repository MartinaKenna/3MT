# Detection failure analysis

Open `results/failure_analysis/index.html` for the complete statistical report,
research references, 12 reviewed crop cases and all sampled two-camera views.

## Protocol

The fixed exploratory sample contains frame IDs 0, 180, ..., 1980 in cameras
1 and 2: 12 instants, 24 images, 521 reference observations and 196 distinct
reference person IDs. It is not 521 independent people or an untouched test set.
The sample includes the sequence tail, which must not subsequently be called
an unseen test set. The sample manifest records original archive members and hashes.

Three pretrained configurations were run on CPU: YOLO26n at 1280 and 1920,
and YOLO26s at 1280. Candidates were generated at confidence 0.05 and filtered
at 0.05, 0.15, 0.25 and 0.5. Evaluation uses one-to-one confidence-ordered greedy
matching at IoU 0.3, 0.5 and 0.75. This is not official WILDTRACK metrics or AP.

## Main results at confidence 0.25 and IoU 0.5

| Configuration | Matched / GT | Recall | Raw precision | Unmatched predictions |
| --- | ---: | ---: | ---: | ---: |
| Nano / 1280 | 338 / 521 | 64.9% | 63.2% | 197 |
| Nano / 1920 | 371 / 521 | 71.2% | 48.9% | 388 |
| Small / 1280 | 348 / 521 | 66.8% | 62.1% | 212 |

Raw precision measures agreement with the supplied GT. Incomplete annotation
coverage prevents interpreting all unmatched predictions as false positives.

- High GT overlap: 157/323 matched (48.6%); low overlap: 181/198 (91.4%).
  High means another GT covers at least 30% of the target's clipped area.
  This is an overlap proxy, not measured visibility or proof of causation.
- Edge-touching boxes: 79/147 matched (53.7%); interior: 259/374 (69.3%).
- Height 100-199 px: 139/252 matched (55.2%); 200-399 px: 158/211 (74.9%).
- The 183 unmatched references comprise 44 competing for qualifying predictions,
  46 recovered only at confidence 0.05, 89 with partial overlap below 0.5, and
  4 with no prediction reaching IoU 0.1. These are diagnostic flags, not causes.
- Maximum-cardinality pairing adds only one match over the greedy evaluator.
- Of 197 unmatched predictions, 151 have maximum IoU below 0.1 with any GT.
  This set has not been exhaustively adjudicated. Cases 9 and 10 visibly contain
  real people; case 5 shows a confident detection with a different box extent.

A descriptive bootstrap resamples the 12 two-camera frame pairs together,
using 2,000 draws and seed 2026. Baseline recall interval: 58.3-72.1%; raw
precision: 59.0-67.4%. Paired recall change: +3.1 to +9.4 percentage points
for 1920 and -0.2 to +3.9 for small. Temporal dependence remains; these are
exploratory intervals, not independent-sample significance claims.

## Research and fine-tuning recommendation

WILDTRACK's original annotation procedure positions 3D cylinders and projects
their rectangles into the cameras. These need not be tight visible-body boxes:
https://openaccess.thecvf.com/content_cvpr_2018/papers/Chavdarova_WILDTRACK_A_Multi-Camera_CVPR_2018_paper.pdf

The WILDTRACK+ extension explicitly adds labels for pedestrians outside the
original detection area to support training 2D detectors:
https://openaccess.thecvf.com/content/ACCV2024/papers/Ma_Multiview_Detection_with_Cardboard_Human_Modeling_ACCV_2024_paper.pdf

Visible-body and full-body prediction are distinct targets in occlusion-aware
pedestrian detection:
https://openaccess.thecvf.com/content_ECCV_2018/html/CHUNLUAN_ZHOU_Bi-box_Regression_for_ECCV_2018_paper.html

Fine-tuning is a reasonable future experiment after auditing label coverage and
box semantics. Investigate WILDTRACK+, add reviewed labels, or define a calibrated
ROI and supported training ignore/masking strategy. Removing labels alone is not
an ignore strategy. Using the union of GT boxes as an evaluation ROI would bias
the result. Training on incomplete full-image labels can penalize real people.

Freeze temporal-block splits with guard gaps, keeping synchronized cameras
together and checking repeated identities. Treat the current sample as development
data. Compare pretrained and fine-tuned weights on the same untouched evaluation
set, including crowded and boundary strata. No training was performed here.

Ultralytics references:
https://docs.ultralytics.com/datasets/detect/
https://docs.ultralytics.com/tasks/detect/
https://docs.ultralytics.com/guides/end2end-detection/

The installed nano backend uses normal NMS at IoU 0.7. No NMS ablation was run;
the crowding findings do not establish that NMS caused the failures.

## Reproduce

```powershell
.\.venv\Scripts\python.exe download_analysis_sample.py
.\.venv\Scripts\python.exe run_detection_analysis.py
.\.venv\Scripts\python.exe summarize_detection_analysis.py
.\.venv\Scripts\python.exe build_failure_gallery.py
.\.venv\Scripts\python.exe build_analysis_report.py
Start-Process .\results\failure_analysis\index.html
```

Completed detector caches are reused when configuration and sample-manifest
hash match. The numerical summaries are recalculated; report prose and visual
case interpretations document this fixed experiment and must be reviewed if
its sample or results change. Source data and results are Git-ignored.

## Raw person counts (independent of box IoU)

The report now includes per-camera totals, all 12 per-instant count comparisons,
a count-over-time chart, and all three model/resolution variants. Baseline
confidence remains 0.25, nano at image size 1280:

| Camera | Annotated observations | YOLO detections | Net difference | Mean absolute difference per image |
| --- | ---: | ---: | ---: | ---: |
| 1 | 273 | 289 | +16 | 3.33 |
| 2 | 248 | 246 | -2 | 4.83 |
| Both | 521 | 535 | +14 | 4.08 |

These totals count camera-frame observations, not distinct individuals. The
24-image set has 3 equal-count images, 13 with extra detections and 8 with fewer.
Camera 1 / frame 00000360 has 19 reference boxes and 19 predictions, but only
10 pairs reach IoU 0.5: equal counts alone do not establish correct localization.

An additional geometric triage flags 53 unmatched references whose candidate
prediction contains, or is contained in, the reference over at least 80% of the
smaller area, with at least a factor-two area difference and IoU below 0.5.
Predictions are larger in 46 cases and smaller in 7. This is not a relaxed
identity evaluator: a large box may cover neighbors, and one prediction may
be flagged for several references. Review the candidates visually before deciding
that their only issue is box extent.

`count_analysis.py` regenerates these sections as part of `build_analysis_report.py`.
Outputs: `counts_per_image.csv`, `count_summary.json`, `box_extent_candidates.json`
and `counts.png`, inside the failure-analysis results folder.
