# Intra-camera detection and tracking: architecture, methodology, and results

Companion document to `docs/project_summary_inter_camera_matching.md`. That document
closes out (and pauses) this project's cross-camera identity-matching work. This one
covers the work that followed a deliberate scope change: the user's explicit
instruction (2026-11-28) to stop improving the cross-camera Matcher and instead focus
on the per-camera detector and tracker -- the stage upstream of everything the
inter-camera document measured. It exists so the single-camera detection/tracking
arc (D61-D65 in `docs/research_log.md`) can be read on its own, without wading through
the full chronological log or the now-paused matching document.

**Honest headline, stated up front rather than buried (superseded -- see Section 12):**
Sections 1-11 below describe this arc's *first* four candidate fixes (D61-D65), all of
which were negative: a lightly-constrained fine-tuned detector, a longer tracker
lost-buffer, a higher evaluation frame rate at small-probe scale, and appearance-gated
association with an already-fine-tuned encoder. None of them clearly helped at the
full-pipeline level, even though the detector fine-tune clearly helped at the narrower
single-image level it was tuned against. **This conclusion did not hold up.** Two later
changes in the same arc -- a full-training-budget detector fine-tune (D72) and
re-testing the frame-rate lever at full scale (D79/D80) -- each produced a large,
real, repeatedly-confirmed improvement at the full-pipeline tracking level, closing
most of the gap to the paper's own single-camera baseline. Section 12 covers this
reversal and the rest of the arc (D66-D86); Sections 1-11 are kept as written because
the negative results they report are still true findings about the *specific*
candidates they tested (a 30%-data/20-epoch fine-tune, a longer lost-buffer, TTA,
appearance gating at default thresholds) -- they were just not the whole story.

## 1. Scope

Scene `s01` (factory), all 16 MTMMC cameras, RGB only, full scenario (frames 0-7362),
evaluated at the project's established 1 FPS rate (stride 23 frames, confirmed from the
scene's own `seqinfo.ini`). No ground truth is used by the detector or tracker
themselves at any point -- only afterward, to score the result. Detection fine-tuning
uses MTMMC's own ground truth as training labels (an explicitly authorized, "closes a
measured bottleneck" exception to this project's general no-training-on-GT posture
for the matching work, consistent with the user's local-GPU-training authorization
noted in `AGENTS.md`). This document does not touch the cross-camera Matcher,
`CameraAgent`, `ObserverAgent`, or `TupleCentre` at all -- those are unchanged from
the state `project_summary_inter_camera_matching.md` describes, and are explicitly
decoupled from everything measured here (see Section 3).

## 2. Architecture (unchanged)

Detection: `detection/detector.py`'s `PersonDetector`, wrapping `ultralytics.YOLO`.
Tracking: `tracking/local_tracking.py`, one adapter instance per camera, each
producing camera-local track IDs from per-frame detections. This arc added a second
adapter, `ByteTrackAdapter`, alongside the pre-existing `BoTSortAdapter` -- same
`TrackedBox`/`completed_tracks()` contract, selectable via a new `build_adapter(backend,
...)` factory. Neither the detector interface nor the tracker contract changed in a way
that affects any other part of the project; `real_tracking_demo.py` and
`mtmmc_real_pipeline_eval.py` (the existing real-pipeline scripts) are unmodified and
still default to BoT-SORT.

## 3. Evaluation methodology: deliberately decoupled from the Matcher

Every number in this document comes from `mtmmc_intra_camera_tracking_eval.py` (new),
which runs detection and per-camera tracking only -- no `CameraAgent`, no
`MatcherAgent`, no cross-camera identity resolution at all. Each camera's own local
track IDs are scored directly against MTMMC's ground-truth person identities, one
`py-motmetrics` `MOTAccumulator` per camera, combined with motmetrics' own
`compute_many(..., generate_overall=True)` -- the standard multi-sequence MOTChallenge
aggregation convention, not an ad hoc average.

This is a deliberate methodological choice, not a shortcut: D54 (the one prior
real-pipeline measurement, inter-camera document Section 9) entangled detector error,
tracker fragmentation, and cross-camera Matcher error into one end-to-end number,
making it impossible to say which stage a change actually helped or hurt. Decoupling
the Matcher here means every result in this document is attributable to the detector
and/or tracker alone. It also happens to be dramatically cheaper to run: D54's
`compare_tracks`/Matcher stage alone took 5.75 hours at ~2000 tracks (an O(total
tracks²) cost); this document's four full-scene configurations together took 24
minutes 40 seconds, because that stage is simply never run.

A consequence worth stating plainly: the IDF1 numbers in this document are **not
comparable** to D54's cross-camera IDF1 (18.3%) or to this project's own GT-oracle
numbers (62-78%, inter-camera document Sections 5-8) -- they answer a narrower
question (single-camera tracking quality only) than either of those. As a sanity
check, this project's generic-detector/BoT-SORT intra-camera number (27.3%, Section 4)
sits above D54's cross-camera number (18.3%), which is the expected direction (removing
the cross-camera fragmentation penalty should raise the number), though the two runs
differ in more than one way (D54 used appearance-gated BoT-SORT; this document's
baseline does not) so this is a plausibility check, not a precise before/after.

## 4. Detector fine-tuning (D61): a real single-image gain, confirmed not to be a pure trade-off

D54 had identified detection recall as the largest measured bottleneck in the real
pipeline: a generic, never-fine-tuned YOLO (`yolo26n.pt`) missed 58.4% of real people
in this scene. `mtmmc_yolo_dataset_prep.py` (new) builds a YOLO-format dataset from
MTMMC's own ground truth with a **temporal** train/val split (not random-frame --
adjacent frames at 23fps are near-duplicates, and a random split would leak validation
information through near-identical neighbors, the same leakage class already caught
once this session for the identity-matching evaluations, D58): 18,848 train images
(stride 5, frames before the 80% cut at frame 5890), 1,024 held-out validation images
(stride 23, frames after the cut, never seen in training). `mtmmc_yolo_finetune.py`
(new) fine-tunes `yolo26n.pt` for 20 epochs (AdamW, lr0=0.001, imgsz=640,
`--fraction 0.3` for turnaround under real time constraints -- a full-dataset run was
not attempted and might do better still, untested).

Evaluated on the 1,024 held-out images, this project's own established IoU=0.5
greedy-match convention (`detection/evaluation.py`, unchanged):

| Checkpoint | Confidence | Recall | Precision | F1 |
|---|---|---|---|---|
| Generic | 0.1 (prior default) | 72.0% | 56.2% | 63.1% |
| Fine-tuned | 0.1 (same default) | 83.0% | 44.2% | 57.7% |
| Fine-tuned | 0.25 | 78.2% | 62.8% | 69.7% |
| **Fine-tuned** | **0.4** | **72.0%** | **74.6%** | **73.3%** |
| Fine-tuned | 0.5 | 64.3% | 81.9% | 72.0% |

At the shared default confidence (0.1), fine-tuning is a real trade-off (higher
recall, much lower precision, net lower F1) -- but a confidence-threshold sweep on the
fine-tuned checkpoint shows this is a threshold-calibration artifact, not an inherent
cost: at confidence 0.4, recall is matched to the generic detector's own default
(71.96% vs. 72.04%) while precision nearly doubles (56.2%→74.6%), for a clearly better
F1 (73.3% vs. 63.1%). **The real lesson is that the confidence threshold is a
first-class hyperparameter that must be re-tuned per checkpoint**, not that fine-tuning
is a pure precision/recall trade-off -- reusing the old threshold unchanged (as D54 did)
would have hidden this gain under a precision collapse.

## 5. Tracker backend (D63): a second adapter, and a clean null result once GMC/ReID are off

A `ByteTrackAdapter` was added (`tracking/local_tracking.py`) using ultralytics' plain
`BYTETracker` directly, with the same per-camera contract as the existing
`BoTSortAdapter`. Six new unit tests cover ID continuity through a missing frame, the
guard against appearance features (ByteTrack has no ReID stage at all -- the adapter
raises rather than silently ignoring `use_appearance` or an appearance-similarity
config), and `build_adapter`'s dispatch; all pass on the cluster (optional
dependencies), alongside the full pre-existing suite with no new failures.

This is reported here as a confirmation, not a discovery: `ultralytics`' `BOTSORT` is
itself a subclass of `BYTETracker` that only adds camera-motion compensation (GMC) and
appearance/ReID association on top of the same IoU+Kalman-filter core -- and this
project's real-pipeline configuration already runs with `gmc_method='none'`. With both
of BOTSORT's actual additions switched off, there is little left for the two backends
to disagree about, and the measurement (Section 6 table) confirms exactly that: IDF1
and MOTA are statistically indistinguishable between the two.

## 6. Full-scene measurement (D63): two honest negative results

Four full-scene (16 cameras, 5136 images/configuration) configurations, no
appearance/ReID in any of them (to isolate detector+tracker-motion-only, and because
ByteTrack has no appearance stage to compare against):

| Configuration | IDF1 | MOTA | ID switches | Fragmentations | False positives | Local tracks |
|---|---|---|---|---|---|---|
| Generic detector + BoT-SORT (buffer=4) | **27.3%** | **18.4%** | 2367 | 1876 | 4250 | 1899 |
| Fine-tuned detector (conf 0.4) + BoT-SORT (buffer=4) | 27.1% | 16.9% | 2537 | 2240 | 5097 | 2032 |
| Fine-tuned detector (conf 0.4) + ByteTrack (buffer=4) | 26.9% | 17.1% | 2507 | 2213 | 5072 | 2031 |
| Fine-tuned detector (conf 0.4) + BoT-SORT (buffer=15) | 26.5% | 16.2% | 3385 | 2571 | 5452 | 1643 |

**Finding 1 -- Section 4's detection gain does not survive at the tracking level.**
Fine-tuned+BoT-SORT is not better than generic+BoT-SORT: IDF1 is flat within noise
(27.1% vs. 27.3%) and MOTA is clearly worse (16.9% vs. 18.4%). The fine-tuned detector
produces more local tracks, more motmetrics-counted false positives, and more
fragmentations than the generic one, despite its much-better single-image operating
point. This is exactly the gap between a narrower proxy metric (single-image detection
F1) and the actual downstream metric (tracking IDF1/MOTA) that this project's own
methodology exists to catch -- reported here as measured, not reframed as a win.

One flagged confound: unlike Section 4's clean held-out val split, this full-scene
window includes some frames (~16% of evaluated frames per camera, those at indices
that are multiples of both the 23-frame eval stride and the 5-frame train stride before
the frame-5890 cut) that were candidates for the fine-tuned detector's own training set
(actual use further depends on the 0.3 training subsample, so true overlap is smaller,
unquantified). This could only bias the result *in the fine-tuned detector's favor* --
so the observed null result is, if anything, a conservative one.

**Finding 2 -- a longer lost-buffer makes tracking measurably worse, not better.** D54
itself had flagged BoT-SORT's short lost-buffer (4 evaluated frames, ~4 real seconds at
this 1 FPS rate) as a plausible, untested cause of its observed fragmentation, and
proposed lengthening it as a concrete next step. Tested directly (buffer=15, ~15 real
seconds): IDF1 drops further (27.1%→26.5%), MOTA drops (16.9%→16.2%), ID switches rise
sharply (+33%, 2537→3385), and fragmentations also rise (2240→2571) -- the opposite of
the intended effect. The likely mechanism (a reasoned inference from the switch
pattern, not independently verified by inspecting individual tracks): at 1 FPS, real
people move substantially between evaluated frames, so holding a "lost" track alive
longer gives its motion predictor more time to drift from the person's true position,
making it *more* likely to be wrongly re-associated with a different nearby detection
rather than correctly reacquiring the same person.

**Taken together:** this arc closes off two plausible-looking candidate fixes with real
measurements showing neither works at the full-pipeline level, and shows the tracker
backend choice is not a lever either, under motion-only operation. No net improvement
to the real intra-camera pipeline is claimed by this document.

## 7. Comparison with the original MTMMC paper

Not attempted at the full-pipeline level in this arc. The paper's own best baseline
(same per-camera-tracking + clustering paradigm, their own detector/tracker/Re-ID stack,
41.6-43.5% cross-camera IDF1) is a cross-camera number, not comparable to this
document's intra-camera-only measurements (Section 3) without re-adding the Matcher
stage, which this arc deliberately did not do.

## 8. Honest limitations

- Single scenario (`s01`), no claim of generalization to other MTMMC scenes.
- Single run per configuration; BoT-SORT/ByteTrack's association is deterministic
  given fixed inputs, so this is a smaller concern than for a stochastic method, but
  still unverified across seeds.
- No appearance/ReID in any Section 6 configuration -- not a replication of D54's own
  real-pipeline numbers (which did use appearance gating), only a decoupled diagnostic
  at a comparable scale and window.
- The train/held-out overlap confound noted in Section 6, Finding 1.
- Only one alternative lost-buffer value (15) was tried against the default (4); a
  finer sweep (6, 8, 10) was not attempted and might reveal a non-monotonic point
  between them, untested here.
- Tracker association thresholds (`match_threshold`, `high_threshold`, etc.) were left
  at this project's existing defaults throughout -- not re-tuned jointly with the
  lost-buffer change, so Finding 2 is not necessarily the ceiling of what retuning
  could achieve.
- `--fraction 0.3` in the detector fine-tuning (Section 4) means a full-dataset,
  full-epoch-budget run was never attempted; it might do better, untested.
- No GPU/compute-cost comparison between the two tracker backends was measured in this
  arc (both are cheap relative to detection in this project's existing pipeline, so this
  was not prioritized, but it is not a measured absence).

## 9. A third probe: evaluation frame rate (D64)

D63's Finding 2 reasoned that the lost-buffer result traces back to large inter-frame
displacement at this project's 1 FPS evaluation rate -- real MOT trackers are designed
for near-native video rates (MOT-Challenge benchmarks run at 25-30 FPS), not a 1 FPS
subsample. If that mechanism dominates, evaluating at a higher rate should help. A
small-scale probe (2 cameras, ~87-second window, generic detector, 1 FPS vs. ~4.6 FPS)
tested this directly: MOTA did improve (18.3%→22.2%), consistent with the mechanism, but
IDF1 -- the identity-continuity metric this project cares about most -- did not (43.9%→
41.4%, if anything slightly lower). This is a mixed result, not the large, clean win the
mechanism would predict if it were dominant, and was not scaled to a full-scene run given
its cost (~4.6x D63's already-expensive passes) and the absence of a clear signal to
justify it at this probe scale. The same probe's own generic-vs-fine-tuned comparison at
this higher rate (41.4% vs. 34.0% IDF1) is a third independent confirmation of Section 6's
Finding 1: the fine-tuned detector underperforms the generic one at the tracking level
regardless of evaluation frame rate.

## 10. A fourth candidate fix: appearance-gated BoT-SORT (D65)

Section 6's four configurations ran with no appearance/ReID stage at all. This
project already has a fine-tuned appearance encoder built for the (paused) cross-camera
Matcher (`weights/osnet-mtmmc-finetuned.pt`, inter-camera document Section 4) --
mechanistically, appearance evidence is the most direct way to prevent exactly the kind
of motion-based wrong re-association that Finding 2 blamed for the lost-buffer result.
D65 turned it on inside the per-camera BoT-SORT association step itself (not the
Matcher), at the same full-scene scale as Section 6:

| Configuration | IDF1 | MOTA | ID switches | Fragmentations | False positives |
|---|---|---|---|---|---|
| Fine-tuned detector, no appearance (repeat of Section 6's row 2) | 27.07% | 16.87% | 2537 | 2240 | 5097 |
| Fine-tuned detector, + appearance | 27.50% | 16.86% | 2517 | 2253 | 5206 |
| Generic detector, + appearance | 27.90% | 16.46% | 2468 | 1931 | 4983 |

The no-appearance repeat reproduced Section 6's fine-tuned+BoT-SORT row exactly
(switches, fragmentations and false positives all identical to the integer), confirming
the evaluation pipeline is deterministic and reproducible across separate runs.
Appearance gating's effect is small and not fully consistent: IDF1 improves slightly in
both detector pairings (+0.43 points fine-tuned, +0.6 points generic) -- a real,
repeatable direction worth recording -- but MOTA does not improve in either (flat for
the fine-tuned pair, clearly worse for the generic pair, -1.94 points), and the ID-switch
count, the metric most directly tied to the mechanism being tested, moves in *opposite*
directions between the two pairs (-0.8% fine-tuned, +4.3% generic). **This is not a
working fix** -- the fourth candidate tested in this arc, and like the first three, it
does not produce a clean, decisive improvement at the full-pipeline level. The
association-similarity threshold itself was left at ultralytics' default and not swept,
which remains a genuinely untested lever (see Section 8).

## 11. What this means going forward

Four literature-obvious "quick fixes" for this project's own previously identified
bottleneck (D54's fragmentation and recall findings) did not pan out when actually
measured end-to-end: detector fine-tuning at its best single-image operating point, a
longer tracker lost-buffer, (at probe scale) a higher evaluation frame rate, and
appearance-gated association with an already-fine-tuned encoder. This is useful, not
wasted, information: it rules out four specific hypotheses with real evidence rather
than leaving them as untested assumptions, and it narrows where the real leverage more
likely is -- not the tracker's buffer length, not the backend choice, not the detector's
raw recall/precision at a single confidence point, not evaluation rate alone, and not
simply switching appearance gating on at its default threshold, but plausibly the
*association thresholds themselves* (IoU match threshold, appearance-similarity
threshold, new-track threshold) jointly retuned for this scene's specific
displacement/occlusion pattern, rather than any one lever flipped on or off in isolation
-- not isolated by this arc. Any next step in this direction should keep the same
decoupled-from-the-Matcher evaluation discipline this document established, so future
candidate fixes get the same honest, narrow attribution these did.

## 12. The rest of the arc (D66-D86): two of the fixes that actually worked

Section 11 was written after four negative results and reads, in hindsight, too
pessimistic -- it is kept above unedited because the attribution in it is still
correct for the specific candidates tested. The arc continued past it with several
more candidates, diagnostic probes, and finally two genuinely positive, large,
independently-confirmed results.

**More negative/mixed probes (D66-D69, D76-D78), briefly:** DIoU-NMS (literature-
validated on CrowdHuman, previously found to hurt on WILDTRACK) improved precision/F1
on MTMMC but not recall (D66) -- a third dataset, a third outcome. Stratifying the
58.4%-miss-rate gap by an occlusion/crowding proxy (D67) found it concentrated almost
entirely on crowded people, and the D61 fine-tune traded recall *away* from exactly
that regime (later found not to hold for the full-budget checkpoint, D76). Test-time
augmentation gave the largest single-image recall gain of any technique tried (D68)
but made tracking measurably worse, not better (D69) -- repeating D61/D63's
proxy-improvement-does-not-survive pattern at larger magnitude. Zero-shot RT-DETR and
a community CrowdHuman-trained YOLOv8n (D77/D78) were tested as alternative
architecture families; neither was dramatically better out of the box than this
project's own generic/fine-tuned YOLO checkpoints.

**Finding 1 (D72): training budget, not a new technique, was the real lever.** A
detector fine-tuned with the *full* available training budget (all images, up to 300
epochs, vs. D61's 30%-data/20-epoch run) was the first candidate in this entire arc
whose single-image gain **dramatically amplified**, not vanished, at the tracking
level -- and in a clean, leakage-checked, held-out-only window:

| Configuration (held-out window, zero train overlap) | IDF1 | MOTA |
|---|---|---|
| Generic (non-fine-tuned) detector + BoT-SORT | 36.43% | 21.08% |
| **Full-budget fine-tuned detector + BoT-SORT** | **55.47%** | **54.46%** |

+19.0 IDF1 / +33.4 MOTA, with false positives falling 81% *while* misses also fall --
a genuine precision-and-recall improvement together, not a threshold trade-off. The
mechanism (D72's own analysis): MOTA/IDF1-damaging failure modes (switches,
fragmentations) are mechanically caused by false or duplicate detections competing
for association, so a detector that is simply more correct removes the raw material
those failure modes feed on -- confirming D54's original diagnosis, just requiring
far more training budget than D61's constrained run to actually show it.

**Finding 2 (D79/D80): evaluating at a realistic frame rate was the second,
comparably-sized lever.** Once the detector-side gain stopped masking it, raising the
intra-camera evaluation rate from 1 FPS to ~4.6 FPS (this project's established
operating point) produced the single largest improvement measured anywhere in this
whole research arc, confirmed at full 16-camera/full-scene scale after an initial
small-probe signal (D79):

| Configuration (full scene, full-budget detector) | IDF1 | MOTA |
|---|---|---|
| 1 FPS (D72's own row) | 44.16% | 52.06% |
| **~4.6 FPS (D80)** | **58.78%** | **84.35%** |

+14.62 IDF1 / +32.29 MOTA. Switch, miss and fragmentation *rates* (per GT appearance,
correcting for the ~4.6x larger scored population) all fall sharply (3.4x-10x); the
one cost is a roughly doubled false-positive rate, a comparatively small trade. D81
found this benefit plateaus and reverses on IDF1 above ~4.6 FPS, and that a longer
lost-buffer still does not help at the new rate -- ~4.6 FPS is this project's
measured ceiling for this lever, not an arbitrary stopping point.

**Together, Findings 1 and 2 close most of the gap to the MTMMC paper's own
single-camera ByteTrack baseline** (64.8% IDF1 / 89.7% MOTA): from D63's original
27.1% IDF1 / 16.9% MOTA to D80's 58.78% / 84.35% -- within ~6 IDF1 points and ~5
MOTA points of the paper, the closest this project's own intra-camera result has
ever come. D82 independently ruled out train/eval-window leakage as the explanation
for either gain (the held-out-only subset shows the same effect, if anything larger).
D83/D84 measured a separate, honestly-reported limitation in the other direction:
the MTMMC-fine-tuned detector does **not** transfer zero-shot to WILDTRACK (a
different scene, people and cameras entirely) without a confidence-threshold
re-sweep, and even then only partially closes the gap -- a real, measured
generalization limit, not a claim that fine-tuning `s01` solves detection in general.

**What this means now (supersedes Section 11):** training budget and evaluation
frame rate, not tracker backend, lost-buffer length, or appearance gating, were
this project's own two working levers for intra-camera tracking quality on MTMMC.
Both are now close to their own measured ceilings (D81 for frame rate; D86 found
resumed training past epoch 52 plateaued by epoch 132, so more epochs are not a
further lever either). The remaining gap to the paper's baseline is intra-camera, not
closed; but the larger remaining gap in the *full*, cross-camera pipeline (see
`project_summary_inter_camera_matching.md` and `research_log.md` D85/D88 onward) is
now attributed mainly to the Matcher/Re-ID stage, not this stage -- see that
document's own later sections for the (so far negative) attempts to close it.
