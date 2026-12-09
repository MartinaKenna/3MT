# Overlap-Preserving Supervision for Crowded Pedestrian Detection

Research proposal v1 — 2026-09-17. Working title, not a claim of established novelty.
No experiments have been run for this method. No numerical gains are predicted.

## 1. Objective and architecture boundary

Improve monocular YOLO pedestrian detection in crowds: recover more individuals and
reduce predictions drifting into neighboring people, while retaining valid overlapping
full-body boxes. Preserve Camera Agents, one shared TupleCentre, one Matcher, one
Observer and decentralized camera beliefs. This proposal changes detector training
only. Tracking and gait remain later consumers, not new components of this experiment.

## 2. What is already known

Visible/full-body prediction, visible-guided assignment and repulsion are existing
ideas. Combining their names with an attention block does not establish novelty.

Closest starting references:

- [Repulsion Loss, CVPR 2018](https://arxiv.org/abs/1711.07752): attraction to the
  assigned person and repulsion from nearby people/predictions.
- [Bi-box Regression, ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/html/CHUNLUAN_ZHOU_Bi-box_Regression_for_ECCV_2018_paper.html): visible/full boxes.
- [V2F-Net](https://arxiv.org/abs/2104.03106): visible detection followed by full-body estimation.
- [Representative Region NMS, CVPR 2020](https://doi.org/10.1109/cvpr42600.2020.01076):
  paired visible/full boxes and suppression using representative regions.
- [Visible Guided Pedestrian Detection thesis](https://etd.lib.nthu.edu.tw/thesis/detail/92016237830680e7d5db965adcd7e93e/?seq=3):
  visible-guided auxiliary head and label assignment; this is a thesis source, not
  evidence of a peer-reviewed novelty claim.
- [Mutual-Supervised Feature Modulation](https://arxiv.org/abs/2010.10744):
  visible/full supervision and feature modulation.

This is a targeted search, not an exhaustive novelty review. Before claiming a new
loss, inspect these methods and relational/overlap-calibrated detection losses in
full, compare equations and implementations, and record any equivalent objective.
If equivalent prior art exists, reposition as a reproduction/extension or reject
the novelty claim. Do not hide an equivalent method under a new acronym.

## 3. Narrow, falsifiable hypothesis

For crowded detection, penalizing *excess intrusion relative to the annotated scene*
may improve localization and simultaneous recovery of neighboring pedestrians more
than penalizing overlap without that reference, under identical data/model budgets.

Example: two valid full-body rectangles may overlap substantially. That overlap
must remain possible. The proposed loss penalizes a predicted box invading a
neighbor's visible rectangle more than its own correct full-body rectangle would.
The new candidate contribution is this annotation-relative objective and its
validated effects, not visible-box prediction itself.

## 4. Minimal method: training-only intrusion penalty

Let B_i be the full-body GT box for person i and V_j the visible-body GT box of a
different person j. Let P_k be a decoded predicted box assigned to i by the existing
YOLO assigner. All boxes use the same augmented-image coordinate system.

Define neighbor coverage:

    C(A, V) = area(A intersect V) / max(area(V), epsilon)

Define excess intrusion:

    e(k,j) = max(0, C(P_k, V_j) - C(B_i, V_j) - delta)

For each GT person i, average e(k,j)^2 over predictions assigned to i and valid
neighbor persons j; then average over persons. This prevents people with many
assigned predictions from dominating the new term.

    L = L_YOLO + lambda * L_excess

Keep the original classification, regression and assignment in the first experiment.
No visible prediction branch, attention, inference-time GT or extra output format
is needed. Visible annotations are privileged training supervision only.

Start the definition at delta=0; treat lambda and any later nonzero tolerance as
validation-selected hyperparameters with a declared budget. Do not invent optimal
defaults. Ignore invalid/ignored annotations; normalize within each image, then
across the batch. Empty assignments/neighborhoods contribute zero, not NaN.

### Exact property and limits

If P_k equals B_i, e(k,j)=0 for every neighbor and any delta>=0. Thus the new penalty
does not oppose an exactly correct GT box solely because people overlap. This is
an elementary property of the definition, not evidence of improved optimization.

It is not sufficient by itself: shrinking a box may reduce intrusion, so retain
standard target regression. It can still conflict with that regression away from
the optimum. Missing detections without positive assignments receive no direct
repair signal. Two nearly identical GT rectangles may remain indistinguishable.
Visible rectangles are not masks: coverage is a geometric proxy, not actual foreign
body-pixel contamination. Do not name the result silhouette purity.

Do not claim that the loss guarantees separation, fixes fully hidden people, or
harmonizes gradients. Measure gradients and failure cases if those claims are studied.

## 5. Implementation boundaries

1. Pin the current Ultralytics version and one model/configuration. Inspect its actual
   decoder and loss interfaces; do not paste a generic YOLOv8 head into YOLO26.
2. Extend the training data path to retain paired full/visible GT rectangles and
   apply precisely the same transforms to both. Respect CrowdHuman ignore regions.
3. Compute the auxiliary loss after assignment and box decoding, using fixed GT
   neighbor geometry. Handle distinct GT IDs explicitly; do not repel predictions
   that are assigned to the same person as though they were different people.
4. Begin with vectorized all-neighbor comparisons. Profile memory; any top-K
   optimization must use a documented GT-derived neighborhood and be tested separately.
5. Keep inference and NMS unchanged for the first comparison. The proposed extra
   operation exists only during training; verify exported/inference outputs and
   measured latency instead of promising a speed guarantee.

Synthetic checks before expensive training: exact GT predictions with heavy overlap
have zero penalty; intrusion into a distinct neighbor gives positive penalty;
empty cases are finite; normalizing image coordinates preserves the ratio; gradients
are finite away from box intersection boundaries; per-person averaging is correct.

## 6. Data and leakage controls

Use [CrowdHuman](https://www.crowdhuman.org/download.html) full/visible annotations
for the primary training comparison. This adds a dataset preparation step; it has
not been downloaded or authorized for a training run by this proposal.

Reserve tuning data within the official training partition, maintaining source-group
separation where available; hold the official validation set for the frozen evaluation.
If that validation set is used for tuning instead, explicitly report it as development
and do not call its final results untouched. Respect official test evaluation rules.

Compare generalization to WILDTRACK without tuning on the current 12-instant sample.
That sample is already development data. Original WILDTRACK rectangles differ from
tight full-body/visible annotation semantics, and coverage is restricted; do not
silently treat all unmatched detections as false positives. Record a separate split
and protocol before any WILDTRACK adaptation. Synchronised views and neighboring
frames must not leak between training and test splits.

## 7. Controlled experiment and paper evidence

Use identical model initialization policy, dataset, augmentations, training schedule,
resolution, inference settings and hyperparameter search budgets:

| Variant | Question |
|---|---|
| Pretrained model, no crowd adaptation | What does training on crowd data change? |
| Standard YOLO fine-tuned on the same data | Necessary main baseline |
| Baseline + conventional Repulsion Loss | Does annotation-relative treatment help? |
| Baseline + visible-neighbor penalty without GT subtraction | Does preserving GT overlap matter? |
| Baseline + proposed excess penalty | Candidate method |
| Proposed loss using full neighbor boxes instead of visible boxes | Is visible-region supervision useful? |

Evaluate standard AP, recall and official crowd miss-rate metrics with ignore handling.
For a diagnostic, define close/overlapping GT pairs *before* evaluation. Under global
one-to-one detection-to-GT matching, report the fraction where both people have
distinct matched detections. Report this alongside overall recall: pair recovery
alone is not a new standard metric or proof of reduced identity confusion.

Stratify by visibility ratio and box size, clearly calling visible-box/full-box area
a proxy for visibility rather than pixel-level occlusion. Count duplicates and inspect
large-box failures. Audit how confidence/NMS affect any gains. A training loss cannot
be credited for benefits produced only by different postprocessing.

Run a small feasibility experiment first, then multiple seeds (planned minimum three)
for credible comparisons. Report variability, actual training cost and inference time.
Use paired image/source-group resampling where appropriate; avoid assuming person
instances or adjacent video frames are independent.

Only after detector gains are established, use an unchanged tracker to test ID switches
and association metrics on appropriate sequences. Gait gains require validated instance
silhouettes and an explicit gallery/query protocol; do not invent WILDTRACK Rank-1
numbers or silhouette-mask metrics from bounding-box-only ground truth.

## 8. Decision gates

- Reject or revise the novelty claim if equivalent loss formulations exist.
- Stop if ordinary crowd fine-tuning explains all improvements.
- Reject the method if it reduces excess overlap by shrinking boxes and losing recall.
- Do not claim generalization from one selected scene, one seed or development tuning.
- If successful, a defensible paper contribution is a simple GT-compatible crowd
  supervision rule plus reproducible evidence about when it helps and fails.

The draft paper should say "we investigate whether" until experiments justify
"we improve". Venue fit and acceptance cannot be guaranteed. A useful negative result
still informs the thesis; it must not be replaced with the previous synthetic table.
