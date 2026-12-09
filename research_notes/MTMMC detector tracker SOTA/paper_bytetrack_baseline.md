# MTMMC Paper: ByteTrack Single-Camera Tracking Baseline (64.8 IDF1 / 89.7 MOTA)

Source paper: Woo, Park, Shin, Kim, Kweon, "MTMMC: A Large-Scale Real-World Multi-Modal Camera Tracking Benchmark," CVPR 2024, arXiv:2403.20225. Primary source fetched: https://arxiv.org/html/2403.20225v1 (full HTML text, read in three passes covering the full ~103,782-character document). Secondary source: official project page https://sites.google.com/view/mtmmc.

## What detector architecture feeds ByteTrack for this baseline?

### Takeaway
The paper does not state which detector produces the bounding boxes used by ByteTrack in the Table 4 single-camera tracking (SCT) results. YOLOX is named only in a separate, earlier person-detection experiment (Table 2), not explicitly tied to the ByteTrack tracking pipeline.

### Cited Findings
- Section 4.1 ("Person Detection") states: "We utilized two well-established detectors, Faster RCNN [54] and YOLOX [25]" — this is in the standalone detection-accuracy experiment (Table 2: mAP results, e.g. YOLOX trained on COCO-Person / evaluated on MOT17 = 34.2 mAP; YOLOX trained on MTMMC-Person / evaluated on MOT17 = 38.3 mAP), not the tracking experiment. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Section 4.1's tracking paragraph names four trackers compared in Table 4: "we employed four state-of-the-art trackers: JDE [67], QDTrack [49], CenterTrack [94], and ByteTrack [85]." No detector backbone is specified for any of them in this sentence. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- The Table 4 caption says: "Following the previous works, we use additional person detection data," naming CrowdHuman (CH) and a "MIX" dataset as optional extra detection-training data for some rows (Misc column) — but the specific ByteTrack row reporting 64.8 IDF1 / 89.7 MOTA has no Misc/extra-data entry, and the caption never names a detector model. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Appendix D, covering a separate SOTA-tracker comparison (BoT-SORT and OC-SORT, Table 12), also does not mention ByteTrack, YOLOX, or any detector backbone. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Appendix C.2 states the framework is "constructed using two well-established public codebases" (mmtracking and fast-reid), and that the authors "adhere closely to the default training recipes provided by these codebases," but this passage names no detector and does not connect to ByteTrack specifically. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)

### Inferences
- Because ByteTrack is implemented through the mmtracking codebase in most public configs, and mmtracking's stock ByteTrack configuration commonly pairs with a YOLOX detector, it is plausible the same detector was reused — but this is an inference from external knowledge of mmtracking defaults, not a statement in the paper. Do not treat this as confirmed.

### Gaps
- The paper never explicitly names the detector architecture feeding ByteTrack in the Table 4 SCT results. This should be reported to the user as "not specified in the paper."

## What training recipe (epochs, data fraction, image size, augmentation) does the paper report for the ByteTrack detector?

### Takeaway
The paper gives only generic optimizer/schedule hyperparameters for "ByteTrack" in a training-recipe table (Table 8); it does not give image resolution, batch size, data augmentation, or data-fraction/scale details tied specifically to this baseline.

### Cited Findings
- Table 8, captioned "Subtasks Training Recipes," lists for the ByteTrack row: 300 epochs, 40 fine-tune epochs, optimizer SGD, learning rate 0.01, momentum 0.9, weight decay 0.0005. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Appendix C.2: "We adhere closely to the default training recipes provided by these codebases" (mmtracking, fast-reid), followed by: "For implementation, we utilized Pytorch v1.10 and CUDA v11.3." Hardware cited elsewhere in Appendix C.2: AMD EPYC 7352 CPU, NVIDIA RTX A6000 GPU. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- No sentence in the document gives an image input resolution for the ByteTrack detector/tracker training. The only resolutions stated anywhere are dataset capture specs: Table 1 lists MTMMC video at 1920×1080; Appendix E gives RGB camera resolution 1920×1080 and thermal camera 320×240 (resized to 1920×1080 for use). — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Section 4.1's "Person Detection" paragraph states that for the (separate) detection experiment, the authors "matched the size of our MTMMC-Person dataset, compiling 60K images sampled at a frame rate of 23 fps" — but this describes the Table 2 detection-accuracy experiment's dataset construction, not explicitly the ByteTrack SCT training data volume. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- No data augmentation strategy is described for ByteTrack or any of the four trackers in Section 4.1.

### Inferences
- The 60K-image, 23 fps MTMMC-Person dataset is the most likely candidate data source if ByteTrack's detector was retrained on MTMMC, given it is the only MTMMC-specific detection dataset described in the paper, but the text does not explicitly state this dataset was used for the ByteTrack SCT baseline specifically (it is introduced in the context of the Table 2 detector-accuracy comparison).

### Gaps
- No image resolution, batch size, or augmentation specifics are given for the ByteTrack baseline anywhere in the paper (main text or appendices).
- It is unclear whether the 300/40-epoch Table 8 recipe is for the detector, the tracker's association/embedding components, or both — the paper does not break this down further.

## Is the 64.8 IDF1 / 89.7 MOTA averaged over all 25 scenarios, a held-out subset, or something else? What frame rate/protocol?

### Takeaway
The paper states the 64.8 IDF1 / 89.7 MOTA as ByteTrack's "upper-bound performance on MTMMC" (trained and tested on MTMMC) in Table 4/Section 4.1, but does not explicitly state whether this is averaged over all 25 scenarios, a subset, or a single validation split, and gives conflicting signals about train/validation/test split usage.

### Cited Findings
- Section 4.1 text: "ByteTrack, after being trained on MTMMC and tested on MOT17, reached an IDF1 score of 69.1% and MOTA of 55.9%" contrasted against "its upper-bound performance on MTMMC (IDF1 of 64.8% and MOTA of 89.7%)." — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Table 4 column headers include: Method, Train on [MTMMC], Eval on MTMMC, Eval on MOT17, Misc, IDF1, MOTA, FP, FN, IDs (per cross-fetch reconstruction of the table; exact row-by-row figures beyond the 64.8/89.7 and 69.1/55.9 pair were not individually re-quoted). — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Section 4 (introductory paragraph to the Experiments section) states: "The experiments are conducted on the train and validation sets of the dataset." This is a general statement for the Experiments section and does not specifically clarify the Table 4 split. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- The only explicit "averaged over scenarios" language found in the document is in the Table 7 caption: "The averaged results of all the testing scenarios are shown" — but Table 7 covers multi-camera tracking (MTMC) results, not the Table 4 single-camera ByteTrack results. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Table 7's multi-camera experiments use 1 FPS sub-sampling, but this is stated for the MTMC experiments specifically, not for Table 4's SCT ByteTrack numbers. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Table 1 states the MTMMC dataset overall is annotated/captured at 23 fps. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)

### Inferences
- None drawn — the split/averaging basis for the specific 64.8/89.7 ByteTrack number remains genuinely ambiguous from the text available.

### Gaps
- The paper does not explicitly state whether 64.8 IDF1 / 89.7 MOTA is an average across all 25 MTMMC scenarios, a subset, or a single validation partition. This should be flagged to the user as unresolved/not specified, rather than assumed to be either.
- The exact frame rate used for evaluating Table 4 (full 23 fps vs. some sub-sampling) is not explicitly stated; the only sub-sampling rate (1 FPS) mentioned in the paper is tied to the separate multi-camera Table 7 experiments.

## Does the paper give any ablation showing sensitivity to less training data or fewer epochs for this baseline?

### Takeaway
No. The only data-scale ablation in the paper uses QDTrack, not ByteTrack, and there is no epoch-count ablation for any tracker.

### Cited Findings
- Table 5 (data-volume/scale ablation) is built around QDTrack, not ByteTrack. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Table 9 (multi-modal ablation) is also QDTrack-based. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- No table or paragraph varies epoch count or training-data fraction specifically for ByteTrack.

### Gaps
- There is no paper-provided sensitivity analysis that would explain why a smaller-budget fine-tune of a ByteTrack-style pipeline might score far below 64.8/89.7. Any such extrapolation would be the user's own inference, not something traceable to the MTMMC paper.

## Was any appearance/ReID component used alongside ByteTrack for this specific baseline, or is this a separate variant?

### Takeaway
The paper does not describe ByteTrack's internal association method (motion-only vs. appearance-augmented) for the Table 4 baseline, and does not mention combining ByteTrack with a ReID model for this specific number; ReID models (AGW, BOT) are discussed only in separate experiments.

### Cited Findings
- Section 4.1's tracker-introduction sentence only names the four trackers (JDE, QDTrack, CenterTrack, ByteTrack) without describing their association mechanisms or any added appearance module for this comparison. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- ReID models (AGW, BOT) are mentioned in the document only in the context of separate Re-ID experiments and the multi-camera (MTMC) pipeline discussion (Section 4.4), not attached to the Table 4 ByteTrack SCT row. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)
- Appendix C.2 states the framework draws on two codebases, "mmtracking and fast-reid," which could imply fast-reid-style appearance features are available in the overall framework, but the text does not state fast-reid was used with ByteTrack for the 64.8/89.7 result specifically. — [arXiv HTML](https://arxiv.org/html/2403.20225v1)

### Inferences
- Standard ByteTrack (as published by Zhang et al.) is motion-only (Kalman filter + IoU matching) by design; nothing in the MTMMC paper contradicts or confirms that the implementation used here deviates from that default. This is background knowledge about ByteTrack generally, not a paper-stated fact about this baseline.

### Gaps
- Whether any ReID/appearance veto or feature was blended into this particular ByteTrack baseline is not stated either way in the paper.

## Is there a public code repository or model zoo with trained weights for this paper?

### Takeaway
No. Neither the paper nor the official project page offers a public GitHub repository, released code, or a model zoo with detector/tracker weights as of this research. The project page offers the dataset only, by request, and states a "test server" will be made available in the future.

### Cited Findings
- Project page (https://sites.google.com/view/mtmmc) states: "We provide baselines and new learning setups on this dataset and set the reference scores for future studies. The datasets, models, and test server will be made publicly available." — [MTMMC project page](https://sites.google.com/view/mtmmc)
- The project page lists only: the CVPR paper PDF, the arXiv PDF, a YouTube video demo, a dataset terms-and-conditions Google Doc, and a Google Drive folder for the dataset itself (shared after approval). No GitHub link, code release, or model/weights download is listed. — [MTMMC project page](https://sites.google.com/view/mtmmc)
- Dataset access is by request only, via email (gritycda@gmail.com), and the page notes access "was suspended from October 2025" with stated resumption "February 1, 2026." — [MTMMC project page](https://sites.google.com/view/mtmmc)
- No GitHub repository link appears anywhere in the arXiv HTML paper text (checked across the full document, including the reference list). — [arXiv HTML](https://arxiv.org/html/2403.20225v1)

### Gaps
- Could not confirm whether a code repository exists under a different, unlinked GitHub URL (e.g., an author's personal repo not linked from the paper or project page) — only the two canonical sources above were checked, per the research scope. A broader GitHub search was not performed beyond what the paper and project page surfaced.
- Did not independently search third-party papers that explicitly reproduce/cite the exact ByteTrack SCT baseline number for corroboration or additional detail; this is a noted gap rather than a checked-and-empty result, since the assignment prioritized the primary paper and project page.

## Overall caution for the report writer

Several of the requested implementation details (detector architecture feeding ByteTrack, image resolution, batch size, augmentation, confidence/NMS thresholds, association-parameter tuning, exact evaluation split/scenario-averaging basis) are **not specified in the paper**. Do not infer or guess defaults in the final report — state these explicitly as unreported. The only concrete numeric details found are: Table 8's generic recipe (300 epochs, 40 fine-tune epochs, SGD, lr 0.01, momentum 0.9, weight decay 0.0005) and the two contrasting ByteTrack numbers in Section 4.1 (64.8 IDF1/89.7 MOTA trained+tested on MTMMC; 69.1 IDF1/55.9 MOTA trained on MTMMC, tested on MOT17).
