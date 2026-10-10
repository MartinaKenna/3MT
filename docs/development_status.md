# Development status

Latest: **D16, 2026-09-25**. See [research log](research_log.md).

The project now routes seven synchronized WILDTRACK camera streams through
seven CameraAgents, one MatcherAgent, the shared in-memory TupleCentre and one
ObserverAgent. The Matcher uses the published TrackTacular BEV detector/tracker.
After 10 head-only fine-tuning epochs on the first 324 training instants, the
selected checkpoint reached **92.02% detection recall, 97.33% precision and
93.84% IDF1** on the official final 40-frame split at confidence 0.5. The public
checkpoint scored 7.08% / 76.54% / 12.97% on the same agent wrapper and evaluator.
This exceeds the current 80–90% recall goal on this test, but the official test
was previously used for baseline threshold diagnostics; external confirmation
is still needed before a paper claim. The validation split was also present in
the public checkpoint's original first-90% training data, so it is not an
independent holdout. See D15 for the full protocol, results and limitations.

Earlier three-camera graph and gait experiments remain historical; see D14
and prior entries in the [research log](research_log.md).

The fine-tuned test replay now has an additional, clearly separate 2D view:
pretrained YOLO26n boxes are overlaid on each camera, WILDTRACK 2D annotations
can be toggled, and calibrated footpoint-to-BEV candidates include nearest and
runner-up distances. YOLO's diagnostic on these 280 images is 45.81% box
precision / 66.54% recall at IoU 0.5. These are not TrackTacular 2D outputs and
must not be confused with its 92.02% BEV detection recall. Candidate distances
and their gap are geometry-only diagnostics, not calibrated uncertainty; the
already-inspected test split is not a fresh evaluation set. See D16.

Updated 2026-09-18, D02. Detector optimization is paused. The full **offline
prototype data flow** runs on real images. Reliable recognition, streaming and
publication validation are still unfinished; integration is not equivalent to accuracy.

| Component | Implemented and exercised | Remaining limitation |
| --- | --- | --- |
| Detection | Existing YOLO26n, real GPU inference | No new optimization/training |
| Local tracking | Actual BoT-SORT per camera; observed boxes, camera-local IDs | Fragmentation/identity contamination at 2 fps; ReID/GMC off |
| Silhouettes | YOLO26n-seg, one-to-one assignment, aligned local NPZ sequences | Visible masks can be occluded/contaminated; not amodal |
| Gait | Pretrained CASIA-E GaitSet, strict checkpoint load, reference forward parity | WILDTRACK transfer and minimum sequence quality unvalidated |
| CameraAgent | Typed completed tracks, time/geometry gates, cosine beliefs, result consumption | Immutable clip-level tracks, no online updating/retraction |
| MatcherAgent | Re-encodes silhouette subsets; explicit missing-evidence abstention | Heuristic pair policy, not the report's future learned cross-encoder |
| TupleCentre | Shared typed storage, deduplication, state revisions | Single process, sequential calls |
| Identity views | Each camera independently resolves shared beliefs; conflicts withheld | Provisional IDs can change; no permanent identity registry |
| ObserverAgent | Atomic JSON snapshots and index; skips unchanged polls | Persistence works; process restart/reconstruction is not implemented |
| Real browser viewer | Actual image playback, boxes, trails, GT layer, silhouettes, decisions | Offline completed-clip replay, not a live video service |

## What ran

Default clip: cameras 1 and 2, filenames 00000000..00000155 in steps of five.
32 synchronized instants, 64 images, 2 fps, 15.5 seconds. CRC and SHA-256 checked.
No GT identity or ground position is supplied to inference or the agents.

| Diagnostic | Camera 1 | Camera 2 | Total |
| --- | ---: | ---: | ---: |
| GT person-view observations | 712 | 670 | 1382 |
| Confirmed observed tracker boxes | 582 | 425 | 1007 |
| Local track fragments | 62 | 54 | 116 |
| Greedy IoU >= .5 reference matches | 297 | 290 | 587 |
| Missed GT observations | 415 | 380 | 795 |
| Unmatched tracked boxes | 285 | 135 | 420 |
| Reference local-ID changes | 80 | 49 | 129 |

Counts are over the sequence, not unique people. IoU conventions and annotation
coverage affect these values. Unmatched boxes are not proven false detections.
ID changes compare consecutive matched appearances, including gaps; they are
not official CLEAR-MOT switches, IDF1 or HOTA.

961 predicted masks were accepted and 56 tracks met the minimum sequence gate.
Four cross-camera pairs passed candidate gates; Matcher scores were .674, .624,
.647 and .513 against acceptance .8. All were rejected. **Zero accepted cross-camera
links** is a measured limitation, not evidence that rejection decisions are correct.
Both camera views agree on current evidence and repeated idle polls are idempotent.

## How to inspect

From the Desktop project directory:

```powershell
.\.venv-gpu\Scripts\python.exe real_tracking_demo.py
```

Use Play/slider, select a track, inspect the masks below both cameras, toggle
Ground truth to compare rectangles, then inspect the Matcher decision table.
The configuration panel shows model provenance and experimental limits.
The lighter `python pipeline_demo.py` remains a fully simulated architectural
demo with accepted, rejected and conflicting associations, requiring only stdlib.

## Verification

- 78 full-suite tests passed; 9 new real-pipeline contract/adapter tests included.
- 16 coordination tests passed with Python `-S`; 5 additional evidence contracts
  pass without site-packages (4 optional real-adapter tests skip in that environment).
- GaitSet CPU parity against pinned OpenGait: max absolute error 0.0 on the tested
  7-frame input; exact checkpoint keys/shapes and weight hash validated.
- Real UI checked in headless Chrome at 1366, 768 and 390 px: playback, navigation,
  GT layer (60 boxes at first instant), silhouette inspection and four Matcher
  results pass, with no JavaScript errors or horizontal page overflow.

## Next development priority

Preserve the detector and agent architecture. Obtain a denser contiguous sequence
and validate local track continuity and mask quality before calibrating gait scores.
Then evaluate cross-camera identity on held-out sequences with official metrics;
replace the Matcher heuristic only with evidence that its replacement helps.
For an online application, add explicit growing-track revision, belief retraction,
identity aliases and restart recovery. These are separate remaining milestones.

No commit, push or new model training. The submission/demo-video reminder remains
in AGENTS.md; nothing has been published.
# D03 update — 2026-09-21

See [continuity milestone](continuity_milestone.md) for the newer paired results,
commands, hardware and timing limitations. Optional OSNet appearance veto reduces
local ID changes from 129 to 74 and 83 to 51 on two clips. IoU-matched coverage
changes from 587 to 540 and 455 to 450. The baseline remains available and unchanged.
There are still zero accepted cross-camera links. The historical D02 status below
is retained for context; it is not the latest experimental result.
