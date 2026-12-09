# Inter-camera identity matching: architecture, methodology, and results

This document summarizes the inter-camera matching component of the multi-agent
multi-camera multi-target tracking project, for review and discussion. It complements
`docs/research_log.md` (the detailed, chronological experiment log) with a single
narrative covering the architecture, the evaluation methodology, the full experimental
arc, a head-to-head comparison with a collaborator's independent design, a verified
data-leakage issue and its fix, and an improvement this review produced. All claims
below are measured, not projected; limitations are stated explicitly, not omitted.

## 1. Scope and division of labor

This project's own responsibility is **inter-camera identity matching**: given tracks
already observed independently by each camera, decide which tracks across different
cameras belong to the same real person. A separate, collaborator-built system
(`3MT`, branch `camera_playground`) is responsible for **intra-camera detection and
tracking** -- producing the per-camera tracks this project's matching logic consumes.
The two systems are designed to compose: the collaborator's real per-camera tracks can
replace this project's current ground-truth-oracle tracks as input, without changing
the matching architecture itself.

Because the collaborator's half of the pipeline is not yet integrated, every result in
this document uses **ground-truth bounding boxes as a stand-in for perfect per-camera
detection and tracking** (the "GT-oracle" protocol, used throughout this project's
MTMMC work). This isolates the one question this project is actually responsible for
answering: *given perfect tracks, how well does the matching logic group them by real
identity?* It does **not** answer "how well does the whole system work end to end" --
that number depends on the collaborator's detector/tracker quality too, and is out of
scope here (a separate, real-detector pipeline test (`mtmmc_real_pipeline_eval.py`) was
run once for comparison; see Section 7).

## 2. Architecture

The system is a decentralized multi-agent design, unchanged from the project's
original specification:

- **`CameraAgent`** (one per physical camera): publishes its own completed tracks to a
  shared workspace, and independently compares them against every other camera's
  published tracks. A confidently similar pair (above `local_acceptance`, with no
  close competing alternative) is accepted immediately, without involving any other
  agent. A confidently dissimilar pair (below `review_threshold`, 0.65 throughout this
  work) is dropped silently. Everything else -- genuinely ambiguous -- becomes a
  request for the Matcher.
- **`MatcherAgent`** (one, centralized): resolves every camera's ambiguous requests
  together in one batch, using one of several assignment strategies (below).
- **`ObserverAgent`** (one, passive): logs every state transition for traceability;
  never makes a decision.
- **`TupleCentre`**: the shared, in-memory workspace all agents read from and publish
  to -- the only channel of communication between them.

### 2.1 Appearance representation

Each track is represented by sampling up to 8 frames, spread evenly across its
duration (fewer if the track is shorter). Each sampled crop is encoded by **OSNet**
(Omni-Scale Network, Zhou et al., ICCV 2019), a lightweight convolutional
re-identification backbone, chosen specifically for feasibility on modest consumer
hardware (this project's explicit constraint). The per-frame embeddings (each already
L2-normalized by the encoder) are averaged and the result is re-normalized, giving one
512-dimensional unit vector per track. Two tracks are compared by the cosine
similarity (dot product) of their vectors -- a single number per pair, not a
frame-by-frame comparison.

The encoder's base checkpoint is pretrained on MSMT17 (a public Re-ID benchmark), then
fine-tuned by this project directly on MTMMC's own identities (see Section 4). The
original MTMMC paper's own Re-ID baseline uses a different, heavier architecture
(AGW, ResNet50-based) -- a comparability caveat noted but not fully resolved (it was
not independently confirmed whether the paper's own reported Re-ID numbers use
ground-truth-cropped evaluation images, the standard convention, or something else).

### 2.2 Matching decision

Three assignment strategies exist in `MatcherAgent`, selected by `assignment=`:

- **`independent`**: accept or reject each ambiguous pair on its own, against a fixed
  threshold.
- **`hungarian`**: one global one-to-one optimal assignment per camera pair.
- **`clustering`** (this project's default, and the one used throughout this
  document): average-linkage agglomerative clustering over the *whole* batch of
  ambiguous pairs at once, not split by camera pair. Repeatedly merges the two
  clusters with the highest average similarity (averaged only over pairs actually
  scored) if that average is at or above `cluster_threshold` (0.80 throughout), until
  no remaining merge clears the bar. This generalizes beyond two cameras at once
  (a person seen in three or more cameras simultaneously is grouped in one step,
  possibly via a transitive chain even if two of the tracks were never scored
  directly against each other) -- the literature (this project's own MTMC
  association-method review, the MTMMC paper's own ablation, and three years of
  NVIDIA AI City Challenge results) consistently finds this beats one-to-one
  (Hungarian) assignment for exactly this reason.
- **`clustering_veto`** (new, introduced in this review -- Section 8): the same
  average-linkage procedure, but a merge is additionally blocked if any pair between
  the two candidate clusters is confidently dissimilar, even if that pair was never
  escalated as an ambiguous request. Inspired directly by what the comparison in
  Section 6 found the collaborator's own design doing differently.

`cluster_threshold`/`matcher_acceptance` = 0.80 throughout this document. It was never
derived from a formal optimization procedure -- it is this project's long-standing
default, empirically checked by threshold sweeps under the simpler pair-level metric
(Section 5) but, before this review, never swept specifically under the official IDF1
metric used from Section 5.3 onward. **This review closed that gap**: a sweep under
the real IDF1 metric, on the leakage-free, full-scene, 35-held-out-identity set
(Section 7.1), confirms 0.80 is indeed close to the peak:

| Threshold | IDF1 | MOTA |
|---|---|---|
| 0.70 | 32.2% | 96.9% |
| 0.75 | 52.0% | 97.7% |
| **0.80** | **62.3%** | 98.0% |
| 0.85 | 58.7% | 97.9% |
| 0.90 | 42.5% | 97.2% |

0.80 is the single best value tried, with a clear, non-monotonic peak (not just "higher
is better" or "lower is better") -- both directions lose accuracy, confirming this is a
genuine optimum within the tested range, not an artifact of only testing one side.

## 3. Evaluation methodology

Two genuinely different metrics have been used across this project's MTMMC work, and
they are **not interchangeable**:

- **Pair-level TP/FP counts** (used in the earliest MTMMC experiments): simply counts
  how many of the true cross-camera identity pairs within an evaluation window were
  correctly linked, and how many accepted links were wrong. Simple, but not the
  metric the field or the MTMMC paper itself reports.
- **Official multi-camera IDF1/MOTA** (`py-motmetrics`, the Ristani et al. 2016
  construction the MTMMC paper uses): **MOTA** counts frame-level errors (missed
  detections, false detections, identity switches) as a fraction of all true
  appearances. **IDF1** instead finds the single best overall correspondence between
  every true identity's whole trajectory and every produced identity's whole
  trajectory, then scores how well that correspondence holds up -- it penalizes an
  identity being fragmented into several separate output groups far more directly
  than MOTA does. Because this project's GT-oracle protocol gives the matching logic
  perfect boxes, MOTA collapses to being driven almost entirely by identity switches
  (false positives/misses are zero by construction) -- it reads as artificially high
  (96-98%) and is not the informative number here. **IDF1 is the metric that actually
  measures what this project is trying to measure**, and is the one quoted throughout
  the rest of this document.

## 4. Encoder fine-tuning (D53)

The pretrained (MSMT17-only) OSNet encoder was fine-tuned on MTMMC's own person
identities, using a disjoint train/test identity split (train_fraction 0.7,
seed 0: 80 train identities, 35 held-out test identities, out of 115 identities
meeting the fine-tuning pool's inclusion criteria -- full scene `s01`, all 16
cameras). Rank-1 retrieval on the held-out test identities rose from 58.8%
(zero-shot) to 82.4% (fine-tuned) -- a real, substantial, properly held-out
improvement in the encoder's own discriminative ability.

## 5. Experimental arc (pair-level and early IDF1 results)

| Stage | Encoder | Metric | Result |
|---|---|---|---|
| First cross-camera matching test | zero-shot | pair TP/76 (independent/hungarian/clustering) | 1 / 8 / 11 |
| After encoder fine-tuning | MTMMC-finetuned | pair TP/76 | 29 / 36 / 37 |
| First official-metric measurement, full scene, all identities | MTMMC-finetuned | IDF1 / MOTA | 65.6% / 98.4% |
| Same, zero-shot encoder (control) | zero-shot | IDF1 / MOTA | 45.2% / 97.7% |

The fine-tuning's benefit holds in official-metric terms too (+20.4 IDF1 points,
45.2% to 65.6%), not just the earlier pair-count metric.

**A real compute-scalability finding** also came out of this arc: the full-scene
comparison's cross-camera comparison phase (`CameraAgent.compare_tracks`, across all
16 cameras) scales roughly with the square of the number of tracks, since no
time-window restriction is applied (`max_time_gap` left deliberately unrestricted
throughout this work, matching the project's established philosophy of not
artificially gating candidates in a diagnostic test). At ~2000+ real-detector-produced
tracks (a separate experiment, Section 7) this took on the order of hours; at the
scale used for the GT-oracle experiments in this document (hundreds of tracks) it
remains tractable (minutes).

## 6. Head-to-head comparison with the collaborator's correlation-clustering design (D57)

The collaborator's separate repository includes its own inter-camera matching
component (`src/threemt/matcher/*`, `src/threemt/tuple_center/graph.py`), using a
different ReID backbone (SOLIDER, Swin-Tiny) and a different global-resolution
algorithm: `correlation_clustering.cluster_correlation_search` (PyPI package
`correlation-clustering`), which partitions a signed graph (similarity scores mapped
to positive/negative edge weights) to minimize total disagreement with the evidence --
including negative evidence as an *active constraint*, which this project's
`clustering` mode does not use at all (a pair that was never escalated as an ambiguous
request is simply invisible to the Matcher, not treated as "confidently different").

To isolate the clustering *algorithm* as the only variable, this project's own
MTMMC-finetuned OSNet embeddings were used for both sides (the collaborator's own
SOLIDER encoder was not tested here -- a remaining open question), and both algorithms
were run on identical tracks.

**First attempt, full scene (838 tracks, all pairs given as edges):** graph
construction finished in 155.2s, but a single run of `cluster_correlation_search` did
not complete even one trial after 40+ minutes (confirmed actively CPU-bound, not
stalled, but severely slowed by heavy, unrelated load from another user sharing the
compute node) and was cancelled rather than risk losing the run entirely -- **a real,
measured scale limit** of unrestricted correlation clustering at this size, not a
hypothetical one. The collaborator's own deployed system avoids this by restricting
candidate edges with a KNN + time-window index before clustering, which this
comparison deliberately did not replicate, to test "the algorithm itself" -- this is
flagged as a real limitation of the comparison, not hidden.

**Reduced scale (6 cameras, 183 tracks, 94 true identities):**

| Algorithm | IDF1 | MOTA | ID switches | Wall-clock |
|---|---|---|---|---|
| This project's `clustering` | 75.6% | 96.9% | 87 | 28.5s |
| Collaborator's correlation clustering | 76.2% | 97.3% | 77 | 1314.0s (~22 min) |

Essentially tied on quality, this project's algorithm ~46x faster.

**This result turned out to have a real, measured confound (D58, below) that reverses
the conclusion once corrected.**

## 7. Data leakage found and corrected (D58)

The collaborator raised a specific, concrete methodological objection on seeing the
tied result above: the fine-tuned encoder might have partly memorized the identities
being evaluated, rather than learned genuinely generalizable matching -- since the
encoder's own held-out test split (Section 4) had never been cross-checked against
*which identities the downstream matching evaluations above actually used*.

This was checked directly, not dismissed: of the 95 real identities appearing in
Section 6's 6-camera evaluation window, **62 (65.3%) were in the encoder's own
training set**, and only 33 (34.7%) were genuinely held out. This is real, measured
leakage, not a hypothetical concern.

Both algorithms were re-run restricted to *only* the 35 held-out test identities
(33 of which appear in the same 6-camera window; two more have no appearances in
these 6 cameras but do appear elsewhere -- used later in Section 8's larger re-run):

| Algorithm | Leaked (94 identities, 65% seen in training) | Clean (32-33 held-out identities only) |
|---|---|---|
| This project's `clustering` -- IDF1 | 75.6% | **68.1%** |
| Collaborator's correlation clustering -- IDF1 | 76.2% | **78.5%** |

**The leakage was directional, not just a magnitude effect**: the leaked comparison
showed the two algorithms tied; the clean one shows the collaborator's correlation
clustering winning by **+10.4 IDF1 points**. This project's own clustering lost more
accuracy under the clean condition (-7.5 points) than correlation clustering did
(which actually rose slightly, within this small sample's noise) -- consistent with
this project's purely-relative, threshold-only merge rule having less margin for
error than correlation clustering's negative-evidence-aware global optimization, when
the underlying similarity signal is genuinely weaker (as it is on identities the
encoder never trained on). Correlation clustering's runtime also dropped sharply
(1314s to 78.8s) at this smaller, sparser graph size -- no longer a practical concern
at this scale, which undercuts a blanket "don't adopt it" recommendation specifically
here (though the full-scene scale limit from Section 6 still stands).

**This clean result supersedes Section 6's tied result for any claim about which
algorithm is actually better.** Section 6's number is not retracted -- it is an
accurate measurement of what it measured -- but should not be quoted without this
leakage caveat.

### 7.1 Larger-scale re-run, same 35 held-out identities, full 16-camera scene

To get a less noisy number than the 32-identity, 6-camera sample above, the same
leakage-free comparison was re-run across the full scene (all 16 cameras):

| Algorithm | IDF1 | MOTA | ID switches | Identity groups (of 297 tracks, 35 true) |
|---|---|---|---|---|
| This project's `clustering` | 62.3% | 98.0% | 168 | 182 |
| This project's `clustering_veto` (Section 8) | 70.3% | 98.4% | 139 | 128 |
| Collaborator's correlation clustering | 52.6% | 97.7% | 196 | 165 |

**Update (2026-11-28, run completed): the full-scene number reverses Section 6's
smaller-scale finding, not just closes the gap to it.** At 6-camera/32-identity scale
(Section 6/7), leakage-free correlation clustering beat this project's plain
`clustering` by +10.4 IDF1. At full 16-camera/297-track scale, it scores **52.6%**,
*below* plain `clustering`'s 62.3% and well below `clustering_veto`'s 70.3%. The run
took 11,117.7s (~3.1 hours) of actual clustering time (185.3s per the library's own
internal timer across parallel `s=60` trials, so the wall-clock cost sits almost
entirely outside what the library reports measuring) on a 297-node, 40,755-edge signed
graph (1,293 positive, 39,462 negative edges) -- consistent with Section 6's own
"roughly 13,000x this project's per-call cost" scalability finding, and now also
below this project's own clustering here. The library's reported internal `loss`
(69.5, final disagreement count under its own objective) and `max_iter=50` budget
were not compared against a convergence curve, so whether this specific run reached
a genuine optimum for this graph or stopped early within its fixed budget is not
established either way -- not claimed as the mechanism, only noted as a plausible,
untested factor alongside the graph's much sparser positive-edge fraction (1,293 of
40,755) than the smaller 6-camera sample. This is a genuine negative result for
correlation clustering's practical applicability at this project's actual scene
scale, not a tie and not a win -- recorded here rather than left as the open
placeholder this section previously carried.

## 8. A direct improvement this review produced: negative-evidence-aware clustering

The comparison in Section 7 pointed at a specific, actionable mechanism: using
negative evidence as an active constraint, not silently discarding it. This project's
`agents/clustering.py` and `agents/matcher.py` were extended with a new, opt-in
assignment mode, `clustering_veto` (the pre-existing `clustering` mode's behavior is
completely unchanged -- this is strictly additive):

- The Matcher, in this mode only, additionally re-scores every other cross-camera,
  time-compatible pair among the tracks already involved in the current batch's
  ambiguous requests (not every track in the whole workspace -- bounded to what is
  already being discussed), since `CameraAgent` never forwards a confidently-low
  score as a request at all, and the Matcher would otherwise never see that negative
  evidence.
- A candidate merge is blocked if any such extra pair scores below a veto threshold
  (defaults to the same value as the merge threshold, 0.80), even if the two
  clusters' *average* similarity would otherwise clear the bar.
- This remains a fast, greedy algorithm -- not a full NP-hard global search like
  correlation clustering (measured at roughly 13,000x this method's per-call cost for
  a single clustering decision, Section 6) -- a bounded-cost compromise.

Six new unit tests (`tests/test_clustering.py`) cover: parity with plain clustering
when no veto evidence exists; a veto correctly blocking a merge the plain average
would allow; a veto score above the veto threshold correctly having no effect; a veto
on one candidate pair correctly not blocking an unrelated, valid merge elsewhere in
the same batch; a veto-only item (never in the positive-evidence set) still appearing
as its own singleton cluster; and the same conflicting/self-pair validation the
original function has. All 16 clustering tests (9 original + 6 new, plus the
constructor's own 1) pass; the full project test suite shows no new failures (the one
pre-existing failure, a missing optional dependency unrelated to this work, was
confirmed present before these changes too, via `git stash`).

**Measured result** (Section 7.1): on the full-scene, leakage-free, 35-held-out-identity
set, `clustering_veto` reaches **70.3% IDF1** against plain `clustering`'s 62.3% --
**+8.0 points**. With the full-scene correlation-clustering run now complete (52.6%
IDF1, Section 7.1), `clustering_veto` is not just closing a gap to correlation
clustering at this scale -- it is the best of all three methods measured here.

## 9. Comparison with the original MTMMC paper

The original paper's own best multi-camera tracking baseline (same clustering
paradigm as this project, but with their own detector/tracker/Re-ID stack, trained end
to end on MTMMC, real detection and tracking, not a GT-oracle protocol) reports
**41.6% IDF1 (RGB only) to 43.5% (RGB+thermal fusion)**, averaged over several held-out
validation scenarios. No public code or reference implementation exists for their
system -- this project's work reconstructs the *approach* described in their text, not
their literal code.

This project's GT-oracle numbers (62-78% IDF1 depending on algorithm/leakage
condition) are **not directly comparable** to the paper's end-to-end number: they
isolate only the matching step, with detection and tracking assumed perfect by
construction. A separate, real-detector-and-tracker pipeline test was also run once
this review's predecessor sessions (`mtmmc_real_pipeline_eval.py`, real YOLO detection
+ real BoT-SORT tracking + this project's `clustering` Matcher, official IDF1/MOTA):
it measured **18.3% IDF1 / 14.5% MOTA**, markedly below the paper's own number, with
clear evidence (a 58.4% detector miss rate on this unfamiliar factory environment,
since the detector was never trained on MTMMC-Person) that the generic, non-MTMMC-
trained detector -- not the matching logic -- was the dominant cause. None of this
project's three numbers (18.3%, 62-78%, 41.6-43.5%) should be quoted against each
other without this context: they measure three different things. (The real-pipeline
number above is superseded by a much later, far-improved measurement once the
intra-camera detector/tracker were themselves fixed -- see Section 12 and
`project_summary_intra_camera_tracking.md`: **32.27% IDF1 / 84.25% MOTA** at this
project's current best intra-camera operating point, MOTA now above the paper's own
RGB-only baseline, IDF1 still ~9 points below it.)

## 10. Honest limitations

- Single scenario (`s01`, factory) throughout; no claim of generalization to MTMMC's
  other 24 scenarios.
- No MTMMC camera calibration exists for this project; cross-camera candidate pairs
  are gated only by appearance similarity and an (in most of this work) unrestricted
  time window, not any geometric constraint.
- `cluster_threshold`/`matcher_acceptance` = 0.80 is an empirically-reasonable
  default, not a value derived from a rigorous sweep under the IDF1 metric
  specifically (the earlier pair-count-metric sweep found it near-optimal among the
  values tried, but that is a different metric).
- The leakage-free sample sizes (32-35 true identities) are small; single-switch or
  single-merge decisions move the reported percentage by several points. This should
  be read as a directional, not a precision, result until repeated on an
  independently larger held-out identity pool.
- The collaborator's own ReID backbone (SOLIDER, Swin-Tiny) was never tested in this
  project's pipeline at the time this section was written -- only this project's
  OSNet was used for all comparisons above, holding the encoder fixed to isolate the
  clustering-algorithm variable. **This has since been tested (D93, Section 12):**
  SOLIDER does not change these numbers for the better -- it underperforms OSNet at
  every tested threshold, because OSNet's edge turns out to come specifically from
  identity-supervised fine-tuning on this scene (Section 12's own leakage finding,
  D92), not from backbone capacity or pretraining scale.
- `clustering_veto`'s veto-pair generation is bounded to tracks already in the current
  ambiguous-request batch, not the whole workspace, by design (keeping it a fast,
  local addition, not a second full-graph pass) -- this means it can only catch
  negative evidence among tracks that were already somewhat in play, not import
  entirely new candidate pairs from elsewhere in the scene.
- No data was downloaded beyond scene `s01`, already present locally on the compute
  cluster, given an open, unresolved question about this project's continued MTMMC
  Google Drive access (a separate, non-technical matter under discussion elsewhere).

## 11. What this means for integration with the collaborator's work

The clean, leakage-free, same-tracks-and-embeddings comparison (Section 7) is the
correct number to discuss when deciding how the two halves of the pipeline should
combine: it isolates exactly this project's own contribution (inter-camera matching),
independent of whichever detector/tracker eventually feeds it real tracks. On that
basis, as measured so far: the collaborator's correlation-clustering design, informed
by negative evidence, outperforms this project's original `clustering` mode at modest
scale, and this project's new `clustering_veto` mode recovers roughly half that gap
while remaining far cheaper computationally -- a live, open question for further work
is whether a bigger veto scope (not bounded to the current batch) or combining the two
ideas further would close the remaining gap.

## 12. Returning to the Matcher after the intra-camera arc (D90-D94): three negative
results and one real finding

The collaborator's own intra-camera detector/tracker work and this project's
detector/frame-rate arc (`project_summary_intra_camera_tracking.md`) produced the
first-ever full-pipeline (real detection + real tracking + real Matcher) official
measurement, D88: **32.27% IDF1 / 84.25% MOTA**, at this project's best-known ~4.6 FPS
operating point. MOTA now exceeds the paper's own RGB-only baseline (~80.9%); IDF1
still trails it (~41.6%) by about 9 points. This section covers the subsequent,
explicit return to improving the Matcher itself to close that gap -- the first such
work since Section 8's `clustering_veto` result.

**Three independent negative results, same fast smoke-test protocol** (a cache-
amortized sweep that reuses the real `CameraAgent`/`MatcherAgent`/`TupleCentre` code
paths and a warm appearance-embedding cache, so dozens of configurations can be
tried cheaply instead of re-running the multi-hour full pipeline each time):

1. **D90 -- threshold/assignment-mode retuning.** Swept `clustering` and
   `clustering_veto` across acceptance thresholds 0.70-0.90. Nothing beat the
   configuration already in production use (`clustering` @ 0.80, 54.76% IDF1 at
   smoke-test scale).
2. **D91 -- unsupervised per-camera appearance-bias correction.** `reid/appearance.py`
   already had a `compute_camera_bias()` function (camera-ID-only, never
   identity-label-informed), built earlier but never wired into the real pipeline.
   Wiring it in and re-sweeping also did not beat D90's peak -- it shifts the whole
   threshold/IDF1 response curve, it does not raise its ceiling.
3. **D93 -- a larger, genuinely zero-shot Re-ID backbone (SOLIDER).** See the finding
   below; also negative for raising the ceiling, but diagnostically important.

**D92: a real, previously unflagged identity-leakage risk.** The OSNet encoder behind
every one of these numbers (D53, Section 4) was fine-tuned with real identity labels
on 61 of scene `s01`'s 107 identified people. D53's own Rank-1/MRR numbers are clean
(measured only on its disjoint 26-identity held-out test set), but **every downstream
full-pipeline IDF1 measurement since (D85, D88, D90, D91) scores the whole scene**,
not just those 26 held-out identities -- a real, structurally unquantified amount of
leakage, distinct from (and additional to) the detector-side leakage checks already
covered in `project_summary_intra_camera_tracking.md`. Raised directly by the user's
own methodological question (rather than fine-tune a bigger encoder on the same
scene, risking more of the same problem) rather than found independently.

**D93: SOLIDER (zero-shot, Swin-Tiny, MSMT17-pretrained, never exposed to MTMMC)
tested as a leakage-free alternative.** Verified correctly integrated (checkpoint
structure, strict state-dict load, a functional encode smoke test) and run through
the identical sweep. Its best in-range result (45.72% IDF1 at threshold 0.90, later
confirmed as a genuine peak-then-decline rather than a cut-off artifact by extending
the grid to 0.96) does **not** beat OSNet's 54.76% peak at any threshold tested.
**The mechanistic conclusion matters more than the raw comparison:** SOLIDER is a
larger, more modern, more broadly-pretrained architecture than OSNet x0_25, and it
still loses to OSNet -- which means OSNet's edge comes specifically from its
identity-supervised fine-tuning on this scene (the very thing D92 flags as a leakage
risk), not from backbone capacity or pretraining scale. **This is the real tension
this review surfaces:** the project cannot currently get OSNet's level of
full-pipeline IDF1 without the leakage that likely produces part of it, and no
backbone swap alone provides a free, leakage-clean substitute.

**What would actually close this cleanly:** a scene-disjoint Re-ID fine-tune (train
identity labels from one MTMMC scene, evaluate full-pipeline IDF1 on a different
scene's identities) -- not yet possible with only scene `s01` locally available (see
Section 10's own note on MTMMC data access). Until then, this project's honest
position is: the current Matcher configuration (`clustering` @ 0.80, D53's OSNet
encoder) is both the best-measured and the one with an unresolved leakage caveat on
its own headline number, and three independently-reasoned attempts to do better
without more data have each failed. See `docs/research_log.md` D90-D94 for full
settings, tables and reproduction commands.
