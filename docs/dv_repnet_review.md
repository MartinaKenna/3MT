# DV-RepNet proposal review

Recorded 2026-09-17. Review only; no detector changes or training performed.

The visible-region-guided detector idea addresses the user's actual goal (separating
crowded pedestrians) without requiring a change to the multi-agent architecture.
However, it is a substantial detector-training research project, not a drop-in patch.
The proposal's performance table is synthetic/expected, not experimental evidence.
Its later wording about recorded improvements and guaranteed real-time compatibility
is unsupported. Do not reuse these numbers as results or literature baselines.

## Technical issues identified by inspection

- The gate F*(1+sigmoid(M)) scales by [1,2]: it boosts activations, not directly
  attenuates contaminating regions as claimed. Its code computes the gate from shared
  features, not from the visible branch. A shared spatial map is not instance-specific.
- A visible bounding rectangle is not a visible segmentation mask. It can still
  contain parts of neighboring people. Strict grid-point gating can yield no positive
  samples for tiny visible regions and needs an explicit fallback/warm-up strategy.
- The loss code calls smooth_l1_loss with default mean reduction before applying
  per-instance weights: it computes mean(phi)*mean(loss), not mean(phi*loss).
- The supposed adjacent visible centroid comes from the full-body adjacent GT box.
  RepBox is described but not implemented. Sigma=15 pixels is not scale-invariant.
- Predicted visible centers can move to reduce the Gaussian repulsion weight instead
  of improving full boxes. If cosine features receive gradients through RepBox, making
  unrelated features similar is another way to reduce the penalty. No demonstrated
  gradient harmonization or prevention of loss conflict follows from these formulas.
- Legitimate full-body rectangles can overlap heavily even when perfectly correct.
  Penalizing overlap must not punish such GT-consistent predictions indiscriminately.
- The custom head is a sketch, not compatible by construction with the installed
  Ultralytics decoding, assignment, loss, trainer, validation and export contracts.
  YOLO variants must not be treated as sharing an identical training/output interface.
- Current WILDTRACK annotation files lack paired visible-body boxes and instance masks.
  CrowdHuman provides visible/full/head boxes, not the mask ground truth required for
  the proposed silhouette metric. Additional annotations or a clearly labeled proxy
  would be required. Cropping a rectangle is not instance segmentation; GaitSet does
  not itself extract clean silhouettes from a crowded RGB crop.
- We have not established TAA or feature contamination as the dominant cause of our
  observed errors; resolution, labels, scoring and postprocessing remain alternatives.

## Prior art checked

- [Bi-box Regression, ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/html/CHUNLUAN_ZHOU_Bi-box_Regression_for_ECCV_2018_paper.html): visible/full-body prediction.
- [Repulsion Loss, CVPR 2018](https://arxiv.org/abs/1711.07752): crowd-aware regression.
- [V2F-Net](https://arxiv.org/abs/2104.03106): visible detection followed by full-body estimation.
- [CrowdHuman annotation documentation](https://www.crowdhuman.org/download.html): vbox/fbox/hbox labels.

These precedents make a blanket novelty claim inappropriate. This targeted search
does not establish whether the precise proposed combination is novel.

## Recommendation, not execution authorization

First establish a conventional crowd-data fine-tuning baseline with identical model,
split and compute budget. Then test one visible-region-guided modification at a time
against that baseline before adding repulsion or attention. Define annotation semantics,
ignore regions and held-out evaluation before training. Measure missed people, duplicates,
box quality and eventual track/silhouette quality separately. Preserve the multi-agent
architecture and do not promise perfect recovery of hidden people.
