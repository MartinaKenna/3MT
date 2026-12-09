# Pretrained GaitSet integration

This is actual learned inference, not a simulated identity vector. It is an
inference-only adapter for OpenGait's CASIA-E GaitSet checkpoint. Its transfer to
WILDTRACK and our predicted silhouettes is **not validated**.

## Sources and verification

- [GaitSet authors and paper](https://github.com/AbnerHqC/GaitSet).
- [OpenGait implementation](https://github.com/ShiqiYu/OpenGait/blob/240e8cf18ae7a06f4ecd630c4e164e98ff17ae23/opengait/modeling/models/gaitset.py), source commit `240e8cf18ae7a06f4ecd630c4e164e98ff17ae23`.
- [OpenGait public models](https://huggingface.co/opengait/OpenGait), checkpoint
  `CASIA-E/GaitSet/GaitSet/checkpoints/GaitSet-60000.pt`, pinned revision
  `77eaf857afc55a17ad560a6401709b57e6789c82`.
- Checkpoint size: 50,517,091 bytes. SHA-256:
  `8c6bd8d24650d077636fc2b2f16f0374d6bb6f7b504a6e9813197927f4daa002`.

`prepare_gait_model.py` checks both size and hash before accepting a download.
The hash was also checked against the repository's LFS metadata. Loading uses
`torch.load(weights_only=True)` and an exact key/shape match, with no ignored weights.
The small network in `gait_encoder.py` independently expresses the reference
architecture for one sequence, without OpenGait's training/distributed runtime.
Preserve attribution and check upstream licensing before redistribution/publication.

`verify_gait_adapter.py` compares it with the pinned reference network classes.
The executed FP32 CPU check used seed 17, seven synthetic input silhouettes of
shape `[7,1,64,44]`, and returned `[1,256,62]` from both implementations:
**maximum absolute difference 0.0**. Evidence: `results/gait_verification/parity.json`.
This proves forward compatibility for the tested input, not end-to-end recognition accuracy.

## Input and output

1. YOLO26n-seg predicts visible instance masks, independently of the detector.
2. Greedy IoU matching assigns each mask to at most one observed local track box.
3. Crop vertical foreground, resize proportionally to height 64 with cubic
   interpolation, align horizontal foreground mass median and pad/crop to 64x64.
   The initial crop comes from a predicted polygon; benchmark silhouettes can differ.
4. Store mask sequences and timestamps in local NPZ files (`allow_pickle=False`).
5. Require at least six masks spanning 2.5 seconds. Otherwise the embedding is absent.
6. Apply the OpenGait-style width crop of ten columns on each side and divide
   grayscale intensities by 255. GaitSet temporal max pooling accepts unordered sets.
7. Normalize each of 62 256-dimensional parts, flatten and normalize again. The
   15,872-dimensional descriptor makes whole-vector cosine equal mean part cosine.
   OpenGait's default evaluator uses Euclidean distance; our cosine policy is an
   explicit project choice, not a claim to reproduce the CASIA-E benchmark metric.

Six sparse masks are an integration gate, not proof of a complete gait cycle.
Walking pattern here means learned body-shape and posture evidence aggregated
across silhouettes. GaitSet's set pooling does not explicitly estimate speed or
direction; the separate trajectory gate checks synchronous ground-plane proximity.

## Matcher behavior

The Matcher re-encodes even/odd silhouette subsets of both tracks and takes the
minimum cosine over their four combinations. This is a deterministic, conservative
consistency check using a trained encoder. It is **not a trained cross-encoder**
and is not established to be more accurate than direct embedding comparison.
The architecture supports replacement through `PairScorer` without changing agents.
Missing evidence yields an explicit abstention (`None` score), never a fabricated match.

The geometric gate applies only to synchronized overlapping views: at least four
shared projected samples, median distance <=1 m and p90 <=2 m. Projection uses
detected box bottoms, which can be wrong under occlusion. No GT identity/position
enters these decisions. Thresholds are prototype settings, not calibrated probabilities.

## Observed limitations

The 32-instant WILDTRACK clip generated 116 local track fragments, 961 masks and 56
eligible GaitSet descriptors. Four pairs reached the Matcher; all scored below .8
and were rejected. No cross-camera identity was accepted. Each candidate has at
least one track below .8 purity under the separate IoU-conditioned diagnostic.
That is evidence of impure geometric matches, not proof of a single isolated cause.
We did not lower thresholds to manufacture an accepted pair.

Next priority: continuity and silhouette quality on denser video, followed by
held-out threshold calibration and cross-camera identity evaluation. Keep the
current detector fixed while doing this. Genuine gait accuracy remains unfinished.
