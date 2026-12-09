# MOT Research Program — Executive Summary

This is a short, honest summary of the extended multi-object-tracking research program recorded in
full detail in `docs/mot_research_program.md` (5700+ lines, dozens of dated experiment entries).
Read this first; go to the full log only for the evidence trail behind a specific claim.

**Bottom line, stated plainly:** this program produced two solidly validated, statistically
significant improvements to this project's own tracking pipeline, plus two candidates with a real
statistical premise. Of those two, C1/C9's mechanism shows a small, real, directionally-consistent
improvement (though only tested on 2 sequences); **C3's mechanism, once honestly aggregated across
all 6 sequences it was tested on (including true held-out data), shows zero wins on the primary
switch-count metric, two small losses, and a net-negative total — it is safe from large harm but
should NOT be described as beneficial.** **None of this is a novel contribution to the multi-
object-tracking field.** Every working mechanism found is a known architecture pattern from the
literature (see "Novelty assessment" below), re-derived and honestly validated inside this project,
not invented. If the goal was a publishable new idea for the field, that goal was not met — this
document says so directly rather than dressing up engineering validation as discovery.

## 1. The two validated contributions (pre-existing, most rigorously checked)

### C15 — Margin-gated ground-plane geometry for ambiguous cross-camera appearance matching
When two candidate cross-camera matches are close in raw appearance similarity (top1−top2 gap
< 0.05, this project's own pre-existing `ambiguity_margin` constant), consult real calibrated
ground-plane distance as a tiebreaker; otherwise trust appearance alone.
- Result: cross-camera Rank-1 accuracy 66.0% → 80.9% (n=94), 18 wins / 4 losses, **p = 0.0043**
  (query-level), **p = 0.00235** (person-level, the correct unit, checked for pseudo-replication).
- Both parameters (sigma=1.0, gap=0.05) are pre-existing project constants, not fit to this outcome.
- The exploratory sweep that first surfaced gap=0.05 survives Holm-Bonferroni correction on its own.
- Limitation: single physical scene (WILDTRACK only — needs real calibration, which MOT17/20 lack),
  so no cross-dataset replication is possible with data on hand.

### C16 — Naive short-track pruning
Drop any tracker track with ≤3 samples, no smarter criterion needed (an "occlusion-justified"
smarter version was tested and adds no measurable value over this simple rule).
- Validated on 3 datasets (WILDTRACK, MOT17, MOT20) with official CLEAR-MOT metrics.
- Net-positive under full MOTA on 2/3 datasets, a very small net-negative on the third (MOT20,
  −0.0006 MOTA) — an honest, real trade-off (fewer switches and false positives, slightly more
  missed detections), not a free win.

## 2. Two new candidates: real premise, working mechanism, no novelty

Both follow the same shape: a statistically real detectability signal, several failed mechanism
attempts, then a working mechanism once appearance verification was added as a second, independent
check before acting.

### C1/C9 — Precision-adaptive track hold duration
Idea: give each lost track a hold budget derived from its own historical motion precision, instead
of one fixed buffer for every track.
- Premise: leave-one-sequence-out validated on 4 real MOT17/MOT20 sequences, **p = 1.94e-06**
  (recovery of genuine fragmentations), **p = 0.0129** (avoidance of false merges).
- Three mechanism attempts without appearance verification: all net-harmful under real official
  MOTA (worse switches, worse MOTA).
- Fourth attempt, with a real OSNet appearance check added before acting: exact parity or a small
  genuine improvement (fewer switches, unchanged MOTA) on the tested sequences.

### C3 — Identity-switch correction (kinematic + bidirectional signals)
Idea: flag a suspected within-track identity switch (two different people getting the same
tracker ID) using cheap signals, verify with appearance before acting.
- Premise: within-track identity switches are common on real MOT data (44/687 tracker tracks,
  ~4× the rate found on WILDTRACK) and highly detectable via motion-prediction "surprise"
  (**p = 3.98e-13**).
- A precision ceiling was found and precisely characterized: no single cheap signal (motion
  kinematics, forward/backward tracking disagreement, association-threshold ensembles) ever
  exceeds ~24% precision alone — not good enough to act on directly.
- Combined mechanism (broad-recall trigger + strict real appearance veto, similarity threshold
  0.55): reaches **exact parity with baseline on 3/4 real MOT sequences**, and on the 4th (largest)
  sequence shows a small IDF1 gain alongside a small switch-count cost.
- **True held-out validation** (two fresh MOT sequences, MOT17-09 and MOT20-03, downloaded after
  every parameter was already fixed): exact parity confirmed on the healthy-baseline sequence
  (MOT17-09); a small switch-count cost on the other, whose own baseline tracking quality was too
  poor for a strong read either way (MOT20-03).
- **Honest aggregate verdict, computed AFTER the fact across all 6 sequences tested (the number
  that matters most): on switch count specifically, the mechanism shows ZERO wins, 2 small losses,
  4 exact ties, and a net-negative total (406→409 switches pooled).** The IDF1 gains mentioned
  above are real but are a different metric and should not be read as "the mechanism helps" —
  the correct, complete summary is **"does not reliably help, and occasionally causes small
  harm on the metric that matters most,"** not a validated improvement.

## 3. Explored and closed (real negative or null results, not failures of process)

- **C2** (episodic multi-exemplar memory): clean null, training-free version tested.
- **C4** (Sinkhorn/iterative assignment refinement): small clean positive alone; the C15-style
  margin-gating trick that worked for C15 does **not** generalize to this IoU-based domain (tested
  directly, null result) — an important, informative negative about a plausible-sounding
  generalization.
- **C5** (density-adaptive entropic regularization): exact null, training-free version.
- **C7 / C7b** (density-gated association cost, live tracker modification): the single worst result
  in the whole program — confirms the standing meta-finding that live tracker changes are risky.
- **C11** (cross-view confirmation during gaps): re-tested with 3× more data; wrong-direction
  result, now a real (not just underpowered) negative.
- **C18 / C18b** (coverage vs. identity-change location): the reversed finding traced to and
  confirmed as a crowd-density confound (ρ = 0.472, p ≈ 0, n = 32,134) — a real methodological
  catch, not a supported hypothesis.
- **C20** (association-threshold ensemble disagreement): novel (checked), technically feasible,
  empirically the weakest signal tried (2.7% precision).
- Several corroboration-signal refinements for C3 (spatial proximity, partner-track termination
  timing): both clean nulls.

## 4. Blocked, not tested

- **C6, C8, C10**: require either fine-tuning (not authorized in this project) or real images for
  MOT17/MOT20 (not downloaded this session, by deliberate disk-space choice).

## 5. Standing methodological findings (the most transferable output of this program)

1. **Full-text literature verification reverses "killed" novelty verdicts at a high rate.**
   Abstract-level novelty checks are not reliable in this field; six previously-abstract-killed
   candidates were reopened once the actual paper text was checked.
2. **Live changes to a tracker's association or lifecycle logic are consistently risky or harmful;
   output-level, post-hoc actions are consistently safe-to-beneficial.** Demonstrated repeatedly
   (five failed live-cost mechanisms for C16's premise; C1/C9's failed live-integration attempt).
3. **A statistically validated premise never implies a working downstream mechanism — each must be
   tested on its own.** True in both directions this session: real premises with no working
   mechanism found (C16's occlusion-refinement idea); real premises that DID eventually yield a
   working mechanism, but only after several honestly-reported failures (C1/C9, C3).
4. **The working architecture pattern found and reused twice this session — a cheap, high-recall
   trigger combined with a strict, real appearance-similarity veto before acting — is a known,
   published pattern** (DeepSORT's cascade matching; ClarityTrack's Motion-Appearance Consistency
   Check; FlowTrack's bidirectional-consistency approach). It is validated here, not invented here.
5. **Self-correction discipline caught a real measurement-scope error before it propagated.** An
   early claim that ground-plane distance was "this session's best detectability signal" (37.2%
   precision) was later found to be measured on an artificially favorable subset; re-measured
   correctly, the real precision was 2.6%. The correction is recorded in full in the main log
   rather than silently fixed.

## 6. Novelty assessment (direct answer to "is any of this publishable")

**No.** Every working mechanism in this program is a re-derivation of an already-published
architecture pattern, applied honestly inside this project's own pipeline. Before implementing any
candidate signal this session, a literature check was run; of seven paradoxical combinations
checked this way, five had existing prior art (some very close), one was technically infeasible,
and one (ground-plane distance for within-camera verification) had no close prior art found but
turned out, after correcting a measurement error, to be empirically too weak to matter. The general
identity-switch-detection design space for MOT appears to be thoroughly covered by existing
literature. What this program has produced instead is:
- two real, statistically solid, dataset-specific validated improvements (C15, C16), and
- a rigorous, reproducible, honestly-self-correcting research process, fully documented with every
  negative result kept rather than hidden.

That process and its two solid results are legitimate, usable outcomes for this project's own
report — just not a new scientific contribution to the field.

## 6b. Reproducing the two validated results directly

No reorganization was done to the project (199 experiment scripts remain in place, per this
project's own preserve-everything discipline) — these are direct pointers into what already exists:

- **C15** (margin-gated geometric tiebreak): `python c15_conditional_geo_tiebreak.py` — regenerates
  `results/c15_conditional_geo_tiebreak_prespecified/report.json` (the pre-specified, confirmatory
  n=94 run, p=0.0043 query-level). **Re-run and verified during this write-up**: exact
  reproduction, 76/94=80.9%, wins=18/losses=4, p=0.0043 query-level, p=0.00235 person-level —
  identical to every number already reported. This is a live, working result right now, not a
  historical artifact.
- **C16 on WILDTRACK** (official CLEAR-MOT via `motmetrics`): `python c16_gate5_prune_official_metric.py`
  — regenerates `results/c16_gate5_prune_official/report.json`.
- **C16 on MOT17/MOT20** (official CLEAR-MOT, naive vs. baseline): `python c16_mot_official_metric.py`
  (needs the `.venv-gpu` environment, which has `motmetrics`, `ultralytics`, and the MOT17/MOT20
  sample data already fetched under `data/mot17_sample/` and `data/mot20_sample/`) — regenerates
  `results/c16_mot_official_metric/report.json`.

## 7. Where to look for more detail

Every number in this summary is traceable to a dated entry in `docs/mot_research_program.md` and a
saved JSON artifact under `results/`. Search that file for the candidate ID (e.g. "C15", "C21") to
find the full experimental trail, including every failed attempt along the way.
