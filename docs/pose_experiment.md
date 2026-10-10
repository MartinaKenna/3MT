# Pose footpoint comparison

Run `.\.venv\Scripts\python.exe pose_experiment.py`, then open
`results/pose/index.html`. Inference is cached in `pose_cache.json`; subsequent runs
only recompute the analysis and offline pages. Tests:
`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.

The experiment uses pretrained yolo26n-pose at image size 1280, confidence 0.25,
CPU, on the same 12 instants and two cameras as the original detector experiment.
No training or identity assignment is performed. Camera agents are unchanged.
Code, report labels and documents remain in English.

Three methods are compared: original detector box bottoms, pose-model box bottoms,
and pose-model ankle midpoints. COCO keypoints 15 and 16 are the ankles
([official documentation](https://docs.ultralytics.com/tasks/pose/)). Both must have
confidence at least 0.5 and be inside the image with a two-pixel margin. The same
box border exclusion applies to both pose variants. There is no one-ankle fallback.
Confidence does not establish visibility. An ankle is above ground contact: directly
intersecting its image ray with Z=0 is a deliberately tested heuristic, not exact geometry.

## Results on this development sample

The detector returns 535 boxes, versus 369 from Pose; these are observations, not
unique people. On the same 278 IoU-associated pose observations with usable estimates:

| Foot estimate | Median position error | 90th percentile |
|---|---:|---:|
| Pose box bottom | 0.254 m | 0.590 m |
| Pose ankle midpoint projected onto Z=0 | 0.906 m | 1.436 m |

Only 18 of the 278 individual estimates improve with ankles. Across all 271 reference
observations shared by the three methods, median errors are 0.241 m (original detector),
0.252 m (pose box), and 0.904 m (pose ankles).
Pose ankle estimates are withheld for 26 border boxes and 21 additional boxes with
unusable ankle estimates; 322 projections remain, including 42 outside the grid.

Using identical pose candidates for a directed nearest-neighbor test within one meter:

| Estimate | Correct | Wrong | Unknown reference | Abstained |
|---|---:|---:|---:|---:|
| Box bottom | 59 | 16 | 2 | 82 |
| Ankle midpoint | 1 | 30 | 0 | 128 |

The candidate rule is intentionally simple, directed C1 to C2 and not one-to-one.
GT is used only to evaluate its choices, via existing IoU box assignments, which can
themselves be imperfect. These conditional counts are not full tracking metrics.
No matching radius or ankle threshold was optimized on these results.

The median ankle midpoint is 20.66 pixels above the box bottom among usable pose
estimates. Inspection of first-frame overlays confirms the upward displacement.
This is consistent with height-related projection bias; the experiment does not
isolate that contribution from pose, calibration, occlusion and annotation errors.

Conclusion: do not replace box-bottom projection with naive ankle-plane projection.
This does not establish that all pose-based localization is unsuitable. Correcting
the anatomical point-to-ground relationship would require a separate validated model.
Keep the current baseline and prioritize explicit uncertainty and ambiguity handling.
Fine-tuning remains a separate, unauthorized experiment.

Outputs include raw coordinates/confidences, model and calibration hashes, paired
statistics, 36 method/frame pages and `comparison.json`. The overlay check PNG was
inspected directly; the generated HTML has not been visually checked in a browser.
