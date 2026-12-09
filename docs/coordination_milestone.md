# Complete coordination milestone

## Report interpretation

The primary source is `project-report.pdf`, pages 1-2. Camera agents process local
tracks, publish compact embeddings and form their own identity beliefs. One
Matcher refines uncertain candidates and writes its conclusion to a shared Tuple
Centre. One Observer persists observations and beliefs. Neither the Matcher nor
the Observer is a central identity controller. This milestone implements that
coordination flow with synthetic, completed tracks; detector research is paused.

## Modules and data flow (implementation plan)

```text
models.py                 Existing frame-local observations (unchanged contract)
track_models.py           Immutable tracks, requests, results and identity views
config.py                 Validated, public matching thresholds
agents.py                 Existing CameraAgent plus track coordination entry points
track_coordination.py     Camera-local similarity, ambiguity and result handling
track_io.py               Validated editable simulation JSON inputs
matcher.py                One MatcherAgent and a configurable mock scoring adapter
identity_resolution.py    Deterministic projection of accepted camera beliefs
workspace.py              Shared in-memory artifacts, idempotent publication
observer.py               One ObserverAgent, polling and atomic JSON persistence
pipeline_demo.py          Reproducible complete synthetic scenario
coordination_view.py      Offline browser replay of artifact and identity changes
tests/                    Coordination, conflicts, persistence and integration checks
```

Flow: completed track -> CameraAgent -> TupleCentre -> other camera's comparisons
-> local accepted belief OR deduplicated request -> Matcher result -> each camera
updates its own belief and identity view -> Observer persists the workspace.
The browser replays snapshots recorded by this actual Python run, not an independent
JavaScript simulation. Dataset identities never enter this flow.

## Minimal model

- A track key is `(camera_id, local_track_id)`. A track has a finite start/end time,
  a nonzero embedding, optional timestamped boxes and an optional local evidence
  reference for later silhouette retrieval. Keys are scoped to one run.
- A belief includes its author camera, canonical pair, similarity, state and
  evidence source. Matcher results have a separate score, not a replacement cosine.
- A request represents one unordered pair regardless of how many cameras ask.
- An identity view contains groups of track keys and conflicts, authored by a
   camera. The Observer records these views without making association decisions.
   Each view identifies the revision of track/belief evidence used to build it.

## Explicit assumptions (not specified by the report)

1. One Python process, sequential polling and one immutable publication per completed
   track. Streaming track revisions, transport and process recovery are future work.
2. Cameras may compare overlapping intervals or intervals separated by at most a
   configurable gap. This is a simple overlapping-camera prototype, not a learned
   travel-time model. Timestamps are synthetic seconds, not inferred WILDTRACK time.
3. Cosine >= 0.90 can be accepted locally, >= 0.65 requests review, and lower scores
   are ignored. If another compatible candidate competes within 0.05 cosine in
   either camera, review is required even for a high score. Scores are not calibrated
   probabilities. All boundaries are configurable.
4. A mock Matcher returns configurable pair scores (default 0.50). Its score >= 0.80
   supports acceptance. It demonstrates orchestration, not recognition quality.
5. Each camera independently projects the same published beliefs into provisional
   identity groups. There is no new global similarity search or central authority.
   A component containing negative evidence or incompatible simultaneous tracks is
   withheld in its entirety. Its tracks remain singleton hypotheses and all of its
   positive edges are flagged for review. This can discard useful links, but does
   not choose an unsupported winner by track-key order. Two different, simultaneous tracks from one camera cannot share an
   identity. This conservative rule assumes a local tracker has removed duplicates.
6. Group IDs derive from the smallest member key. They may change after merging;
   snapshots retain history. They are run-scoped hypotheses, not permanent person IDs.
7. Persistence is atomic JSON snapshots plus an index, with no database. Restarting
   the demo creates a new run. This is not an event broker or crash-recovery system.
8. Existing annotation, YOLO and synthetic observation demos remain available.
   Real tracking, silhouette extraction and gait embeddings are separate milestones.

## Validation objectives

Demonstrate local acceptance, ambiguous acceptance and ambiguous rejection; both
cameras converge on the same groups; one request/score per pair; repeated polls are
idempotent; invalid scores cannot publish a result; simultaneous same-camera tracks
and explicit negative evidence cannot silently merge through a third track; saved
snapshots reload independently. Unit tests do not import ML packages or need a GPU.
