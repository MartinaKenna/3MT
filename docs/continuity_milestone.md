# Local continuity milestone (D03)

The architecture remains unchanged. OSNet supplies optional appearance evidence
to each camera's local tracker. GaitSet still supplies cross-camera gait evidence;
one Matcher refines candidates and one Observer persists workspace snapshots.
Reference identities never enter those inference paths.

## Measured development results

Each clip contains 32 synchronized instants from two cameras (64 images), sampled
at 2 fps. Clip A covers 0–15.5 s; clip B covers 16–31.5 s. Detector outputs and image
hashes are checked for equality between each baseline/candidate pair.

| Diagnostic | A baseline | A OSNet veto | B baseline | B OSNet veto |
| --- | ---: | ---: | ---: | ---: |
| Observed tracker boxes | 1007 | 996 | 917 | 978 |
| Local track fragments | 116 | 115 | 104 | 115 |
| IoU >= .5 reference matches | 587 | 540 | 455 | 450 |
| Reference local-ID changes | 129 | 74 | 83 | 51 |
| Minority-reference observations within tracks | 180 | 120 | 94 | 58 |
| Eligible gait sequences | 56 | 51 | 52 | 53 |
| Matcher requests | 4 | 12 | 1 | 3 |
| Accepted cross-camera links | 0 | 0 | 0 | 0 |

The veto rejects associations below appearance cosine .6, including the
low-confidence association stage that otherwise uses geometry alone. This is
an opt-in experimental profile, not a replacement for the baseline. ID-change
counts improve, but clip A loses 47 matched observations. Lower mixing is also
affected by fragmentation. These are diagnostics, not official HOTA/IDF1 or
CLEAR-MOT switch counts. Adjacent clips are not independent identities; some
frames were previously used in detector development, so clip B is not a pristine
holdout. No generalization or publication-quality claim follows from this table.

## Cost and provenance

Hardware: NVIDIA GeForce RTX 3050 6GB Laptop GPU; PyTorch 2.11.0+cu128,
Ultralytics 8.4.155. Saved measurements below are single-run stage times in seconds,
not repeated latency benchmarks. Cached detector and silhouette results exclude
fresh model inference; do not interpret these figures as end-to-end FPS.

| Stage | A baseline | A veto | B baseline | B veto |
| --- | ---: | ---: | ---: | ---: |
| Local tracker association | .125 | .317 | .156 | .318 |
| Additional OSNet appearance | 0 | 17.076 | 0 | 17.657 |
| Gait encoding | 1.469 | 1.475 | 1.762 | 1.628 |
| Matcher | .422 | .456 | .174 | .297 |
| Detector cache hits / 64 | 64 | 64 | 0 | 64 |

OSNet x0.25 MSMT17 weights are hash-pinned; the vendored architecture has an MIT
license and pinned source provenance in `third_party/`. The encoder strictly
loads its checkpoint. Appearance is not a walking pattern and is not supplied
as an extra cross-camera identity decision in this milestone.

## Reproduce and inspect

From the project root, choose a new output directory for each run:

```powershell
.\.venv-gpu\Scripts\python.exe real_tracking_demo.py --person-reid --config configs/real_pipeline_osnet_veto.json --output results/real_tracking/my-veto --no-open
.\.venv-gpu\Scripts\python.exe real_tracking_demo.py --data data/tracking_sequence_next --person-reid --config configs/real_pipeline_osnet_veto.json --output results/real_tracking/my-next-veto --no-open
.\.venv-gpu\Scripts\python.exe export_tracking_report.py --run results/real_tracking/next-osnet-veto --output results/real_tracking/next-osnet-veto/replay.html
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests -v
```

Existing evidence is in `results/real_tracking/{release-check,osnet-veto,
next-baseline,next-osnet-veto}`; paired comparisons are `osnet-audit` and
`next-audit`. The export command reconstructs the viewer without model inference
and refuses changed source images.

The optional `--synchronized-matcher` re-encodes only exact shared timestamps.
It needs at least six shared masks spanning 2.5 seconds and otherwise abstains.
This is specific to synchronized observations, not a general clock-alignment
solution. It records shared counts, spans and all four subset similarities in
`matcher_evidence.json`. Acceptance stays at .8. The original scorer remains the
default, and the experiment does not lower thresholds to force links.

For an existing run, `audit_synchronized_matcher.py --run PATH --output NEW.json`
compares the saved requests on GPU without changing saved tracks or beliefs.

Executed on both clips: 15 existing requests, 12 scores and three abstentions.
All scores remain below .8 (clip A range .459–.705; clip B .561 and .576).
Shared-time scoring alone does not solve identity matching. A complete run in
`next-synchronized-check` confirms two rejected requests, one unresolved
abstention, converged camera views and idempotent idle polling. The original
whole-track reports remain unchanged. 92 tests pass. The optional viewer was
checked at 1366, 768 and 390 px with playback, GT, masks and no JS errors/overflow.

## Rejected alternatives and remaining work

A torso-color splitting guard preserved all boxes but increased clip A's ID
changes from 129 to 141. Plain OSNet integration without the explicit veto gave
136. Neither is promoted. Historical local-tracking evaluation was corrected to
enforce one-to-one GT assignment and include partly visible boxes; historical
reports are retained and must not be silently compared across protocols.

Cross-camera identity is still unresolved. Better local continuity does not
validate GaitSet transfer from CASIA-E, silhouette quality, or Matcher thresholds.
The next priority is denser synchronized real video with verified alignment to
calibration, followed by continuity/mask evaluation and separate threshold
calibration. Original video download attempts encountered provider quota pages;
the annotated archive is 2 fps and no intermediate frames have been fabricated.
The supplied Reddit discussion motivates synchronization and calibration checks,
but does not establish that a suggested model will solve these failures.

Online growing-track revisions, belief retraction, stable identity aliases and
restart recovery remain separate development tasks. No commit or push was made.
