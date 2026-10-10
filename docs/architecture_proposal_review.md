# Review of the proposed uncertainty-driven architecture

Recorded 2026-09-17. This is a review of a user-supplied proposal, not an accepted
specification or implemented system. The proposal combines tuple coordination,
ground-plane geometry, gait, evidential learning and selective expensive matching.

## Useful research question

Can ambiguity-driven Matcher requests reduce computation and transmitted payload
while retaining association accuracy compared with always-on refinement?
This is testable without initially modifying YOLO or introducing distributed services.
It is a hypothesis; originality and superiority have not been established.

## Corrections needed

- Original scope: camera-authored decentralized beliefs, one shared TupleCentre,
  one Matcher, one Observer. Regional centres, multiple Matchers and a globally
  fused Dirichlet in the workspace change responsibilities; the proposal omits the
  Observer. Shared coordination does not imply physically distributed or fault-tolerant storage.
- Claims of universal centralization, guaranteed scalability, solved occlusion,
  absent prior art and 100-fold bandwidth savings are unsupported by this review.
  A literature search is not proof of absence. Source references need claim-level mapping.
- An embedding of 128 float32 values alone occupies 512 bytes. A full tuple below
  500 bytes requires a specified compression/quantization representation. Neither
  GaitSet's output dimension nor message rates/crop sizes can be assumed. Measure
  serialization, update frequency, fan-out, retries and crop traffic.
- Dirichlet classification does not directly provide continuous footpoint covariance.
  The fixed identity-class set M is undefined for previously unseen identities.
  Pairwise same/different association is a simpler modeling target if learned
  uncertainty is later justified. Confidence is not calibrated epistemic uncertainty.
- With alpha=e+1 and S=sum(alpha), evidence mass e/S is not the expected categorical
  probability alpha/S. EDL's epistemic interpretation itself requires validation.
- J Sigma J-transpose is useful first-order uncertainty propagation, conditional on
  a known calibration and input covariance. It does not fix systematic footpoint bias.
  The sum of covariances in Mahalanobis distance assumes independent errors; shared
  calibration/model errors and correlated observations need explicit treatment.
- Large covariance lowers Mahalanobis distance: compatibility is not strong identity
  evidence. The exponential-times-cosine score is not a calibrated probability and
  cosine can be negative. Never merge identities from this expression alone.
- Repeated asynchronous evidence addition can create confidence without new evidence.
  Require provenance/event IDs, idempotency, aging and revocation/conflict handling.
  State update rules are not yet a defined belief-propagation algorithm with guarantees.
- Triggering only on high epistemic uncertainty misses confidently wrong decisions.
  Include competing candidates, incompatible assignments, stale evidence and abstention.
  A low Matcher call rate alone says nothing about retained accuracy.
- Simultaneous geometric proximity is inappropriate for non-overlapping-camera
  handovers. Such cases require travel-time/transition constraints and appearance.
- Gait requires appropriate sequences/silhouettes; the current sparse 12-instant
  development sample cannot validate a gait or temporal tracking pipeline.
- Specify detection distance thresholds and dataset protocols; MODA is not inherently
  tied to one meter. Separate detection, identity and system metrics. Payload estimates
  in one Python process are not measurements of deployed network latency/scalability.

## Suggested bounded evaluation, not yet implemented

Keep the original architecture and establish direct ground-plane evaluation first.
Then compare never-call, always-call, ambiguity-triggered and random-triggered Matcher
policies under matched call budgets, identical observations and the same refinement model.
A mock Matcher validates coordination only, not real recognition gains. Measure
correct/wrong/abstained associations, coverage, calls and serialized bytes; later measure
actual runtime/latency. Test uncertainty calibration on separate data if a learned head
is added. Preserve our negative pose result: uncertainty does not automatically correct bias.

## Selected sources checked

- [TrackTacular](https://arxiv.org/abs/2403.12573): relevant BEV detection/tracking;
  not evidence of a comprehensive absence of decentralized alternatives.
- [EvidMTL](https://arxiv.org/abs/2503.04441): monocular semantic surface mapping,
  not direct validation of evidential multi-camera identity matching.
- [Original EDL classification paper](https://papers.neurips.cc/paper_files/paper/2018/hash/a981f2b708044d6fb4a71a1463242520-Abstract.html).
- [Deep Evidential Regression](https://papers.neurips.cc/paper_files/paper/2020/hash/aab085461de182608ee9f607f3f7d18f-Abstract.html): regression is a distinct formulation.
- [EDL uncertainty critique](https://arxiv.org/abs/2402.06160): theoretical/empirical
  limitations of interpreting learned evidence as faithful predictive uncertainty.

This was a targeted technical review, not an exhaustive review of every cited source.
