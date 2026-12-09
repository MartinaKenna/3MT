# Training-Free (Inference-Time-Only) Techniques to Improve Detector Recall in Crowded/Occluded Scenes

## Test-Time Augmentation (TTA): multi-scale/flip inference, averaged/fused — what gains, at what cost?

### Takeaway
Documented TTA gains for YOLO-style detectors on COCO (a generally sparse, not crowd-dense, benchmark) are modest — roughly +1.2 mAP and +1.5 mAR — at a measured ~1.8x inference-time cost (22.4ms to 39.5ms per the same source family) and reportedly "~2-3x" per Ultralytics' own guidance. No source found reports TTA numbers specifically on a crowded/occluded pedestrian benchmark (CrowdHuman, CityPersons, WiderPerson); this is an established general-purpose technique, not one specifically validated for crowd/occlusion gains.

### Cited Findings
- YOLOv5 on COCO: TTA (3 scales + left-right flip, merged before NMS) raised mAP from 0.504 to 0.516 and mAR from 0.681 to 0.696; small-object AP rose from 0.351 to 0.361 — the largest relative gain was on small objects — [Ultralytics YOLOv5 TTA tutorial](https://docs.ultralytics.com/yolov5/tutorials/test-time-augmentation/)
- Reported inference cost for TTA: "typically about 2–3x slower"; upscaling to ~30% larger resolution gave the best results in Ultralytics' own benchmarks — [Ultralytics YOLOv5 TTA docs](https://docs.ultralytics.com/yolov5/tta)
- A separate ensembling benchmark from the same YOLOv5 docs family reports 22.4ms (single model) vs. 39.5ms (ensemble) per image, i.e. ~1.76x cost — [Ultralytics model ensembling docs](https://docs.ultralytics.com/tutorials/model-ensembling/)
- Scale-aware AutoAugment: adding multi-scale testing to a strong FCOS baseline raised AP from 48.5% to 51.4% (not a crowd-pedestrian benchmark, not like-for-like with YOLO) — [arXiv:2103.17220](https://arxiv.org/pdf/2103.17220)
- GBD-Net: multi-scale feature pooling at test time gave "no obvious improvement"; a separately reported 0.4–0.7% mAP gain in that paper came from a box-voting threshold change, not from TTA itself — [arXiv:1610.02579](https://arxiv.org/pdf/1610.02579)

### Inferences
- TTA is cheap to implement (built into Ultralytics via `augment=True` / `--augment`) and reliably gives a small, non-zero mAP/mAR bump, with disproportionate benefit for small/distant pedestrians — relevant to crowded factory scenes where people are often partially occluded and small in frame, but this inference is not directly evidenced by a crowd-specific study.
- Because TTA's gain comes from merging multiple scale/flip detections via NMS or box fusion, its crowd benefit should compound with (not substitute for) a crowd-aware fusion stage (Soft-NMS/WBF) rather than standard greedy NMS — this is a reasonable architectural inference, not a cited, measured claim.

### Gaps
- No source found quantifies TTA specifically on CrowdHuman, CityPersons, WiderPerson, or any comparable dense-pedestrian/industrial-crowd benchmark. All located numbers are COCO-general or non-pedestrian.
- No source found isolates the inference-cost multiplier precisely for "3-scale + flip" as a controlled, independently reproduced benchmark across hardware; the 2–3x figure is Ultralytics' own documentation claim, not an independent paper.

---

## Multi-scale / tiled/sliced inference (SAHI) — documented recall gains for pedestrian/crowd detection, and inference cost?

### Takeaway
SAHI (Slicing Aided Hyper Inference) has strong, paper-reported AP gains (+5–7 AP from slicing-only inference, +12.7–14.5 AP cumulative with slicing-aided fine-tuning) but these are measured on **aerial small-object datasets (VisDrone, xView)**, not on any pedestrian/crowd benchmark — no source located applies SAHI to CrowdHuman/CityPersons/industrial-pedestrian scenes with measured recall numbers. Inference cost scales roughly with tile count and is not independently benchmarked in FPS/ms terms in any source found; this is a documented, well-established technique for small/distant objects in large images, but its crowd-pedestrian recall benefit is inferred, not directly measured.

### Cited Findings
- SAHI (Akyon et al.) reports inference-only AP gains of 6.8% (FCOS), 5.1% (VFNet), 5.3% (TOOD) on VisDrone and xView aerial datasets; cumulative gains with slicing-aided fine-tuning plus SAHI inference reach 12.7% (FCOS), 13.4% (VFNet), 14.5% (TOOD) — [arXiv:2202.06934](https://arxiv.org/abs/2202.06934v2)
- The SAHI abstract/paper does not report recall specifically, and does not evaluate on any pedestrian or crowd dataset — only VisDrone and xView aerial imagery — [arXiv:2202.06934](https://arxiv.org/abs/2202.06934v2)
- A Roboflow/`supervision` cookbook applies SAHI (via `sv.InferenceSlicer`) to head-detection crowd counting, but the recall figure cited there (39.2) belongs to that project's own model/dataset, not to a controlled SAHI-vs-baseline ablation — [Roboflow SAHI notebook](https://supervision.roboflow.com/latest/notebooks/small-object-detection-with-sahi/)
- Inference cost grows with tile count; slicing the full image (including empty background) wastes compute, "the inference cost increases with increase in the number of tiles," causing inefficiency on sparse scenes — [ROI-Gated SAHI, arXiv:2608.23923](https://arxiv.org/pdf/2608.23923)
- An adaptive-slicing follow-up (ASAHI) reports 20–25% inference-time reduction versus baseline SAHI on VisDrone2019 and xView, implying baseline SAHI's overhead is substantial enough that this reduction is a headline result — [arXiv (ASAHI), per search summary of arXiv:2604.19233]
- SAHI's own documentation recommends matching tile size to the detector's training resolution (e.g., 512–640px slices for a 640x640-trained YOLO model) — [SAHI docs: sliced inference guide](https://obss.github.io/sahi/guides/sliced-inference/)

### Inferences
- Because SAHI's benefit is concentrated on small/distant objects in a large frame, it is plausible that it would help detect distant/small pedestrians in a wide industrial camera view — but this is an inference from the small-object motivation, not a measured pedestrian-crowd result; the technique was not validated on occlusion/overlap-driven misses (its mechanism addresses object *size*, not inter-object *overlap suppression*, which is a different failure mode than crowd occlusion).
- No independently reproduced wall-clock/FPS multiplier was found; practitioners should expect overhead proportional to the number of tiles (e.g., 4 tiles ≈ roughly 4x detector forward passes before accounting for overlap and merge cost), which the project should measure directly on its own data rather than assume from a published number.

### Gaps
- No pedestrian/crowd-specific SAHI recall or AP numbers found anywhere in this search (CrowdHuman, CityPersons, WiderPerson, MOT-style crowd scenes, or any industrial-pedestrian dataset).
- No controlled, independent inference-time multiplier (ms or FPS) for standard SAHI (as opposed to the adaptive ASAHI variant) was found.

---

## Soft-NMS / Weighted Boxes Fusion (WBF) tuned for dense/occluded scenes — documented gains vs. standard NMS, and availability?

### Takeaway
Soft-NMS has multiple, partially conflicting, paper-reported recall gains on CrowdHuman (roughly +1–3 recall points over greedy/standard NMS in two independent tables), but several papers report it also increases false positives and can even hurt the miss-rate (MR⁻²) metric, with effects that are detector-dependent (helps Faster R-CNN, can substantially hurt RetinaNet). WBF has no located study directly benchmarking it on a crowded-pedestrian dataset (CrowdHuman/CityPersons); its motivating argument (both NMS and Soft-NMS discard boxes rather than averaging localization across sources) is well documented, and it is readily available as the standalone `ensemble-boxes` pip package, but is primarily evidenced on COCO/Open Images and 3D point-cloud multi-model ensembling challenges, not single-model crowd-pedestrian inference.

### Cited Findings
- PS-RCNN (CrowdHuman val): Soft-NMS + RoI Align reaches 92.88 recall, a reported +2.26-point gain over its baseline (85.66 → ... → 92.88 in their table; MR 0.64 → not directly comparable across rows) — [arXiv:2003.07080](https://arxiv.org/pdf/2003.07080)
- NOH-NMS paper's own CrowdHuman val comparison table: Soft-NMS reaches 90.6 recall / 86.4 AP vs. Greedy-NMS at 87.8 recall / 85.1 AP (a ~+2.8 recall gain), with MR⁻² roughly unchanged (44.6 vs. 44.7) — [arXiv:2007.13376](https://arxiv.org/pdf/2007.13376)
- Double Anchor R-CNN reports Soft-NMS results "not optimistic" for human detection: it "maintains lots of long-tail detection results for improving recall at the expense of bringing more false positives" — [arXiv:1909.09998](https://arxiv.org/pdf/1909.09998)
- A visible-feature-guidance paper found Soft-NMS boosts mAP for Faster R-CNN but barely moves MR⁻², while for RetinaNet it "substantially degrades performance by adding false positives in crowds" — [arXiv:2008.09993](https://arxiv.org/pdf/2008.09993)
- Original Soft-NMS paper (Bodla et al., ICCV 2017): COCO AP gains of +1.3 (R-FCN) and +1.1 (Faster R-CNN); PASCAL VOC 2007 gain of +1.7 for both detectors; Deformable-RFCN state-of-the-art improved from 39.8% to 40.9% AP with a single model — [arXiv:1704.04503](https://arxiv.org/abs/1704.04503)
- "Detection in Crowded Scenes" paper reports only a ~+0.5 AP gain from Soft-NMS on COCO minival (37.5 → 38.0 AP with an FPN baseline), explicitly noting COCO's crowdedness is low so this is an expected small gain there (i.e., the technique's benefit should be larger on genuinely dense benchmarks) — [arXiv:2003.09163](https://arxiv.org/pdf/2003.09163)
- A crowded-scenes NMS-IoU analysis found nearly 10% of ground-truth instances lost after standard NMS at IoU 0.5 on a crowded pedestrian benchmark — [NMS by Representative Region, arXiv:2003.12729](https://arxiv.org/pdf/2003.12729)
- WBF (Solovyev, Wang, Gabruseva): fuses (averages, confidence-weighted) all boxes instead of discarding any, and the paper argues NMS/Soft-NMS "cannot produce averaged localization predictions from different models effectively"; evaluated on Open Images and COCO detection challenges (achieving top results there), and a 3D variant won Waymo Open Dataset / Lyft 3D Object Detection challenges — [arXiv:1910.13302](https://arxiv.org/pdf/1910.13302)
- WBF is readily implemented as the standalone, pip-installable `ensemble-boxes` package (`pip install ensemble-boxes`; also implements NMS, Soft-NMS, Non-Maximum Weighted), with the reference implementation at github.com/ZFTurbo/Weighted-Boxes-Fusion — [PyPI ensemble-boxes](https://pypi.org/project/ensemble-boxes/1.0.8); no evidence found that Ultralytics natively bundles WBF (only that it supports model ensembling via multi-weights loading, which presumably still uses NMS for the merge — not independently confirmed from Ultralytics docs for WBF specifically).
- A 2025 fisheye traffic-surveillance paper compared NMS, Soft-NMS, NMW (Non-Maximum Weighted), and WBF as ensembling/fusion stages with a data-driven confidence cutoff, reporting WBF "keeps spatial evidence from overlapping predictions" — but this is a traffic/fisheye context, not a pedestrian-crowd benchmark with reported recall deltas — [arXiv:2510.20016](https://arxiv.org/pdf/2510.20016)

### Inferences
- Soft-NMS is well-established *and* has specific CrowdHuman-measured recall gains (two independent re-implementations both show +2 to +3 recall points over greedy NMS), making it the best-evidenced "training-free, crowd-validated" technique in this research; however, its cost is added false positives / a possibly flat or worse MR⁻², so recall improvement is not "free" — it must be weighed against a precision/MR cost that varies by detector architecture.
- WBF's crowd-pedestrian benefit is currently a reasonable extrapolation from its general "it doesn't discard boxes" design principle plus the documented NMS-at-IoU-0.5 ground-truth loss (~10%) in crowds — but no paper located directly measures WBF (as opposed to Soft-NMS or NMW) recall gains on CrowdHuman/CityPersons. Treat this as an untested-but-plausible transfer, not a validated claim.
- WBF's largest documented use cases are *multi-model/multi-checkpoint ensembling* (its original design purpose), not *single-model standard NMS replacement*; applying it to a single detector's own TTA-generated boxes (multi-scale/flip) is architecturally reasonable (same "don't discard, average" logic) but unvalidated by any source found here.

### Gaps
- No source found directly benchmarks WBF against standard NMS or Soft-NMS on CrowdHuman, CityPersons, WiderPerson, or an equivalent dense-pedestrian/industrial-crowd dataset with reported recall/precision/mAP deltas.
- No source found reconciles why PS-RCNN and NOH-NMS report different absolute Soft-NMS recall numbers (92.88 vs. 90.6) — these are different papers' own re-implementations/baselines, not a single controlled comparison, so the ~+2 to +3 point gain range should be treated as an approximate, not precise, expectation.

---

## Lowering confidence threshold + crowd-aware NMS/WBF (combined strategy) — has this been evaluated for crowded pedestrian scenes?

### Takeaway
No source found evaluates the specific combined strategy (lowered confidence threshold feeding a crowd-aware Soft-NMS/WBF stage) as a unit on a crowded-pedestrian benchmark with reported deltas. The two mechanisms are well understood separately — lowering the confidence threshold predictably trades precision for recall, and standard NMS independently discards true positives in dense crowds at typical IoU thresholds — and prior work argues these interact (more low-score candidates admitted by a lower threshold increase the burden on whatever suppression/fusion stage follows), but this specific combination is an unaddressed gap in the literature surveyed here.

### Cited Findings
- Lowering the confidence threshold directly increases recall at a precision cost: one practitioner example cited by Roboflow showed recall falling from 100% to 74.4% when the threshold was raised from 0.30 to 0.50 (i.e., recall dropped as threshold rose) — [Roboflow: How to Set a Confidence Threshold for Object Detection](https://blog.roboflow.com/how-to-set-a-confidence-threshold-for-object-detection/)
- Standard/greedy NMS imposes a recall ceiling in crowded scenes independent of confidence threshold: "nearly 10% of ground-truth instances lost after standard NMS at IoU 0.5" in a representative-region NMS analysis — [arXiv:2003.12729](https://arxiv.org/pdf/2003.12729)
- A crowded-scenes paper (cited in the Soft-NMS search) notes that at a *high* confidence threshold (0.6–0.7), Soft-NMS recall becomes roughly equal to the standard-NMS baseline — implying the Soft-NMS recall benefit is threshold-dependent and emerges mainly at lower/moderate thresholds, which is indirect support for combining a lowered threshold with Soft-NMS/WBF, but not a direct test of the combination — [cited within search results on Soft-NMS/CrowdHuman, specific paper title not independently confirmed; treat with caution]
- End-to-end detector research argues NMS itself caps recall in crowds regardless of confidence threshold tuning: ground-truth annotations passed through NMS reached only 95.0% recall in one cited analysis, motivating NMS-free (not just NMS-tuned) approaches — [What Makes for End-to-End Object Detection?, arXiv:2012.05780](https://arxiv.org/pdf/2012.05780)
- Convnet-based learned NMS work claims to beat greedy NMS at *any* fixed IoU threshold specifically on crowded pedestrian scenes, implying that threshold tuning alone (confidence or IoU) cannot fully recover the recall lost to greedy suppression — a training-based approach, so not itself training-free, but relevant context for why a training-free threshold+NMS-variant combination is unlikely to fully close the gap — [A convnet for non-maximum suppression, arXiv:1511.06437](https://arxiv.org/pdf/1511.06437)

### Inferences
- The combination is architecturally coherent (lower threshold → more candidate boxes, including correct-but-low-confidence occluded detections → crowd-aware fusion/suppression stage recovers them instead of discarding as near-duplicates) and is consistent with each mechanism's separately documented behavior, but it has not been validated as a unit in any paper located in this search. This should be reported to the project as a plausible, low-risk, training-free experiment worth piloting and measuring directly — not as an evidenced technique.
- Because lowering the confidence threshold increases the number of low-score boxes Soft-NMS/WBF must process, and Soft-NMS's own crowd benefit was reported to shrink at higher thresholds (per the one source above, treated cautiously), the *combination* plausibly has a larger recall benefit than either technique alone — but quantifying this requires a direct pilot measurement on the project's own data, as no literature source does this.

### Gaps
- No controlled ablation study found that isolates "confidence threshold x NMS-variant" as a 2D grid on a crowded-pedestrian benchmark with recall/precision/mAP reported at each cell.
- The one source describing Soft-NMS recall converging to baseline at high (0.6–0.7) confidence thresholds was recovered only as a secondary citation inside a search-engine synthesis, not independently verified by direct fetch; its specific paper identity and exact numbers could not be confirmed in this session and should be treated as low-confidence until verified directly.

---

## Other training-free techniques: checkpoint ensembling, multi-resolution ensembling

### Takeaway
Multi-checkpoint/multi-model ensembling (fusing predictions from several already-trained detectors or the same detector at different resolutions) has documented recall/mAP gains in general object detection, including a large relative small-object recall improvement in one COCO study, but again no source found applies this specifically to a crowded-pedestrian benchmark. The clearest documented cost is near-linear scaling of inference time with the number of ensemble members. A related but distinct technique — Stochastic Weight Averaging (SWA) of checkpoints into a single model — gives a reported AP gain with zero added inference cost, but this requires extra training epochs, so it does not satisfy a strict "no further training" constraint.

### Cited Findings
- YOLOv5 ensembling (multiple `--weights` checkpoints): mAP rose from 0.504 to 0.515 and mAR from 0.681 to 0.689, at a cost of 22.4ms (single model) vs. 39.5ms (ensemble) per image (~1.76x) — [Ultralytics model ensembling docs](https://docs.ultralytics.com/tutorials/model-ensembling/)
- Faster R-CNN on COCO (Speed/accuracy trade-offs paper, 2016): a five-model ensemble achieved "a relative improvement of nearly 60% on small object recall" over the prior best result, but required "~50 end-to-end network evaluations per image" — [arXiv:1611.10012](https://arxiv.org/pdf/1611.10012)
- A satellite-imagery ensembling study found that combining ensembling with TTA and Bayesian dropout "removes most false detections without affecting recall," and separately notes that pushing recall above ~90% "can only be achieved through voting-based techniques" in their setting — [arXiv:2202.10554](https://arxiv.org/pdf/2202.10554)
- Stochastic Weight Averaging (SWA) for object detection: averaging checkpoints from 12 extra training epochs with cyclical learning rates yields "about a 1.0 AP gain" with no added inference cost — but this requires additional training, so it is **not** a strictly training-free/inference-only technique, included here only as a contrast case — [cited within search results on checkpoint ensembling; specific paper not independently fetched, treat as a search-engine synthesis]

### Inferences
- Ensembling's documented small-object recall benefit (COCO, +~60% relative) suggests it would plausibly help crowded, partially-occluded pedestrians too (a related hard-detection regime), but this is inference by analogy, not direct crowd-pedestrian evidence.
- Ensembling cost scales roughly linearly with the number of member models/checkpoints/resolutions, which is likely prohibitive for anything beyond 2 members in a near-real-time setting, but may be acceptable for the project's "offline completed-clip processing" use case described in the project's own development status docs.

### Gaps
- No source found evaluates checkpoint or multi-resolution ensembling specifically on CrowdHuman/CityPersons/industrial-pedestrian crowd scenes.
- The SWA citation above could not be independently verified by direct fetch in this session (recovered only via search synthesis) and is flagged accordingly; also note it is a training-time technique, not inference-only, so it falls outside this report's strict scope and is included only as a boundary case for comparison.
