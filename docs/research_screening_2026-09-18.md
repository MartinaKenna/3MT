# Research screening: external-view evidence for suppression decisions

Date: 2026-09-18. Status: research in progress; no validated novel improvement.

## Question and scientific boundary

The user requested a real literature gap, an implemented solution, measured gains and defensible novelty, while preserving the agent architecture. These are separate acceptance criteria. A missing search result cannot establish absence from all literature. A development improvement cannot establish generalization. This screening does not satisfy all four criteria and must not be presented as a publication-ready contribution.

## Closest prior work and excluded novelty claims

| Source | Relevant established mechanism | Consequence for our claims |
|---|---|---|
| [Hofmann, Kiechle and Rigoll, Late Fusion for Person Detection in Camera Networks, CVPRW 2011](https://mediatum.ub.tum.de/doc/1107258/920877.pdf) | Delays suppression until multi-camera information is combined, modeling detection/projection uncertainty with probabilistic fusion. The indexed author-paper abstract was available; direct PDF retrieval through the web reader timed out. | Neither delayed multi-view NMS nor uncertainty propagation is new by itself. |
| [Nassar et al., Simultaneous Multi-View Instance Detection With Learned Geometric Soft-Constraints, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Nassar_Simultaneous_Multi-View_Instance_Detection_With_Learned_Geometric_Soft-Constraints_ICCV_2019_paper.pdf) | Learned geometric relations for simultaneous instance detection across views. Primary-source indexed text was available; direct full-paper fetch failed. | Generic cross-view geometric detection refinement is prior art; exact mechanism comparison needs full-paper review. |
| [Cortes et al., siaNMS, 2020](https://arxiv.org/abs/2002.08239) | Siamese re-identification suppresses duplicate proposals across cameras in a 3D detection pipeline, also aggregating LiDAR frustums. | Multi-camera NMS is established. This differs from our within-camera suppression veto, but blocks the broad claim. |
| [Lopez-Cifuentes et al., Semantic-driven multi-camera pedestrian detection, KAIS 2022](https://link.springer.com/article/10.1007/s10115-022-01673-w) | Combines detections and refines per-view location/size through scene geometry and semantic segmentation. Includes WILDTRACK. Full article reviewed. | Returning improved per-camera boxes is already studied, including without target-scene fine-tuning. |
| [Phan et al., MVDGC, preprint 2026](https://arxiv.org/abs/2607.00273) | Joint BEV positions and image-view boxes through cylindrical queries and geometric constraints. Abstract and HTML reviewed. | Joint multi-view 2D/ground-plane refinement is not an unexplored task. |
| [He et al., Bounding Box Regression with Uncertainty, CVPR 2019](https://arxiv.org/abs/1809.08545) | Localization uncertainty informs merging neighboring detections. | Uncertainty-aware post-processing alone is not novel. |
| [Fisch et al., Conformal Prediction Sets with Limited False Positives, ICML 2022](https://proceedings.mlr.press/v162/fisch22a.html) | Selects prediction sets under constraints on incorrect candidates. | Merely adding a false-positive budget/conformal threshold is insufficient novelty. |
| [Andeol et al., Conformal Object Detection by Sequential Risk Control, 2025](https://arxiv.org/abs/2505.24038) | Post-hoc risk control for sequential detection tasks. | Risk-controlled object detection is established; assumptions and exact differences must be explicit. |

Searches covered multi-camera/multi-view/cross-view detection, NMS, suppressed proposals, uncertainty propagation, false suppression, per-view refinement, selective decisions, conformal control and counterfactual evidence. This is targeted screening, not an exhaustive systematic review. Failure to find an identical external-witness rule is not proof of novelty. The source papers' performance numbers are not our reproduced baselines.

## Tested hypothesis

Can an independently selected pair of detections in another camera veto a destructive local NMS decision without substantially increasing duplicates?

The prototype freezes the peer camera's own NMS output, projects box-bottom points, checks bounded pixel-perturbation sensitivity, requires distinct compatible peer detections with a nearest-alternative margin and separated peer boxes, then optionally preserves a local candidate that ordinary NMS would suppress. Rescued boxes never become their own external evidence through feedback. No reference identities or GT coordinates enter this inference rule.

This is a feasibility implementation, not a novel-method claim. Two-pixel perturbations are sensitivity envelopes, not calibrated uncertainty intervals or statistical guarantees. They do not model systematic footpoint error or calibration error.

Frozen settings: same CrowdHuman-tuned `baseline_large_seed17` checkpoint, 1280-square letterbox, candidate confidence .25, ordinary NMS .7. External witnesses: confidence .5, independent NMS .5, maximum ground distance 1 m, separation .4 m, alternative margin .15 m, peer IoU below .3. Ablations remove the perturbation envelope or use ground distance alone. A negative control replaces the peer frame with another time from the same camera. DIoU .6/weight 1 is included only as a fixed-confidence diagnostic, not a matched-precision ranking.

## Actual results

Development: 12 previously explored instants, 24 camera images, 521 GT observations.

| Method | Matched | Unmatched predictions | Duplicate matches | Recovered overlapping GT pairs / 318 |
|---|---:|---:|---:|---:|
| Ordinary NMS | 425 | 885 | 52 | 165 |
| Ground-distance veto | 433 | 1,057 | 164 | 178 |
| External witnesses with perturbation envelope | 425 | 885 | 52 | 165 |
| External witnesses without envelope | 427 | 895 | 60 | 168 |
| Wrong-time witnesses without envelope | 426 | 892 | 59 | 166 |

Validation: 11 additional instants (frame IDs 90, 270, ..., 1890), 22 images, 446 GT observations. Settings were not retuned on these images. IDs and exact image hashes do not overlap the original image sample. The recording, camera configuration and potentially people are shared; this is not an independent-scene or independent-identity test. It is not the official WILDTRACK benchmark split.

| Method | Matched | Unmatched predictions | Duplicate matches | Recovered overlapping GT pairs / 225 |
|---|---:|---:|---:|---:|
| Ordinary NMS | 358 | 834 | 36 | 103 |
| Ground-distance veto | 364 | 963 | 128 | 112 |
| External witnesses with perturbation envelope | 358 | 834 | 36 | 103 |
| External witnesses without envelope | 358 | 846 | 47 | 103 |
| Wrong-time witnesses without envelope | 358 | 839 | 41 | 103 |

WILDTRACK does not label every visible person outside its annotation region. Therefore unmatched predictions are NOT independently verified false positives. Duplicate counts mean an unmatched prediction overlaps an already-matched, image-clipped GT box at IoU >= .5; they are diagnostic, not human-reviewed duplicate labels. Pair eligibility uses image-clipped GT IoU >= .1; recovery requires two distinct one-to-one matches. These are 2D detection observations, not unique identities or tracking scores.

The guarded variant does nothing on either real sample. The unguarded variant's small development gain disappears on new images. The shuffled control also changes development counts, weakening attribution to true synchronized evidence. The monocular distance variant trades modest extra matches for many additional duplicates. None is established as an improvement at equal precision. Do not promote any of these variants to production.

## A measured opportunity, not a literature gap or a deployable result

A GT-only maximum-cardinality bipartite matcher measures how many annotations could be covered by selecting existing raw proposals. It is an oracle diagnostic only.

| Selection stage | Development / 521 | New images / 446 |
|---|---:|---:|
| Ordinary NMS, operational greedy evaluator | 425 | 358 |
| Same NMS output, optimal one-to-one matching | 428 | 360 |
| Raw candidates >= .25, optimal one-to-one matching | 463 | 402 |
| Raw candidates >= .05, optimal one-to-one matching | 499 | 425 |

At the fixed .25 score floor, ordinary NMS loses up to 35 and 42 matches respectively relative to the raw-candidate oracle (optimal matching on both sides). This establishes selection headroom in this checkpoint/sample; it does not say those people are identifiable without GT, nor that all can be rescued at acceptable precision. The 3/2-match differences between greedy and optimal evaluation are evaluation effects, not detector gains. Lower confidence adds more potential candidates but also noise.

## Engineering verification and corrections

- Added `suppression_witness.py`, `run_witness_pilot.py`, `prepare_witness_validation.py`, `witness_opportunity.py` and five regression tests. The original agent architecture and default demos were not changed.
- Initial `results/witness_pilot` is invalid as an efficacy experiment: invalid peer projections were incorrectly treated as close alternative candidates, blocking decisions. Regression tests now cover this. Do not quote its null result as scientific evidence.
- Later pre-final diagnostics used unclipped GT boxes for pair/duplicate/oracle calculations, while the evaluator clipped them. This was corrected; all tables above use `results/witness_pilot_final` and `results/witness_validation_final`. An oracle invariant now requires raw .05 >= raw .25 >= NMS optimal >= NMS greedy.
- In the first exploratory timing, ordinary NMS unnecessarily ran geometry too. Final baseline dispatch skips geometry. Final component timings were approximately 1.7 ms/image ordinary NumPy NMS and 25 ms/image witness selection. These are single-pass diagnostics, not rigorous hardware benchmarks; reuse E17 for the repeated baseline/DIoU timing comparison.
- CUDA inference used the local RTX 3050 Laptop 6GB, FP32, batch 1. No retraining, commits or pushes. All 48 unit tests passed.
- Full candidate predictions, per-image counts, decision events, frame/image manifests and code/checkpoint hashes are preserved. `results/` and downloaded datasets are ignored by Git; preserve artifacts separately when preparing a report.

## Decision and remaining research

The broad claimed gap is contradicted by prior work. The narrow external-witness prototype is not supported by its new-image result. Renaming it or weakening gates until a favorable number appears would not establish a contribution.

One remaining candidate question is **how to calibrate the incremental error risk of a cross-view correction when local suppression and peer association are both uncertain**, using only frozen detector outputs and without circular evidence. This is a hypothesis to compare against late fusion, geometric refinement and conformal decision methods, not an established unexplored gap. Current box-bottom witnesses do not supply enough measured discrimination for it.

Before another learned or calibrated solution, the required experiment is to identify recoverable *missed GT instances*, label whether individual suppressed candidates are true recoveries versus duplicates, and compare geometry-only evidence against actual visual evidence on scene-separated data. Those labels are evaluation/training-only and must remain outside CameraAgent inputs. Any claimed win must beat ordinary/DIoU/Soft-NMS and appropriate published multi-view methods with matched selection budgets, measured compute, frozen hyperparameters and a fresh evaluation split. A gait claim additionally needs identity-pure silhouette sequences and downstream recognition evaluation; bounding boxes alone cannot establish it.

## Reproduction

Use the GPU virtual environment from the Desktop repository:

```powershell
.\.venv-gpu\Scripts\python.exe prepare_witness_validation.py
.\.venv-gpu\Scripts\python.exe run_witness_pilot.py --output results/witness_rerun
.\.venv-gpu\Scripts\python.exe run_witness_pilot.py --data data/witness_validation --output results/witness_validation_rerun
.\.venv-gpu\Scripts\python.exe witness_opportunity.py --output results/witness_rerun
.\.venv-gpu\Scripts\python.exe witness_opportunity.py --data data/witness_validation --output results/witness_validation_rerun
```

Completed result folders are protected against accidental overwrite. The validation images are now consumed research data and must not be reused as an untouched test after further tuning.
