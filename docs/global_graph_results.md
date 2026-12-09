# Conservative global graph result

The candidate graph is an orchestration layer over the existing tuple-centre
protocol. It receives accepted `TrackBelief` records from the MatcherAgent,
applies mutual-best and same-camera conflict constraints, and emits identity
groups. It does not consume raw appearance diagnostics and it does not use
ground-truth labels during inference.

| Run | Input | Selected links | Correct | Incorrect | Unevaluable | Conditional precision | Reference-pair recall |
|---|---|---:|---:|---:|---:|---:|---:|
| weighted appearance baseline | MatcherAgent accepted beliefs | 7 | 43 | 1 | 11 | 0.9773 | 0.0726 |
| initial two-camera mutual-best graph | same accepted beliefs | 7 | 43 | 1 | 11 | 0.9773 | 0.0726 |

The equality was expected: with two cameras and no third-view evidence, the
initial graph was regression-safe but could not add independent evidence.
The earlier raw-diagnostics graph experiment selected extra edges and reduced
precision, so it remains a rejected negative control. A real gain requires at
least a third camera (or another independent evidence source) and a new replay;
this implementation is ready for that input without changing the macro
CameraAgent/MatcherAgent/TupleCentre architecture.

## Dense three-camera replay

The official C3 video was recovered with bounded range access. On the same
151-frame, 10 fps interval as the existing C1/C2 tracks, the frozen appearance
matcher gave 18 correct, 0 wrong, and 9 unknown identity pairs; the previous
C1/C2 matcher result was 5/0/2. The component graph used only accepted
MatcherAgent beliefs, selected 26 edges, and yielded 21/0/9: three additional
GT-verifiable identity pairs were supported by a consistent three-view cycle:
C1 track 54, C2 track 56, and C3 track 65 all map to annotated person 186.
Frame-link precision was 0.9773 for the graph (172 correct, 4 incorrect, 60
unknown); recall was 0.1247 over 1,379 annotated reference pairs. This single
WILDTRACK segment is development evidence, not a generalization claim.

The interactive replay is at `outputs/global-graph-dense-c123-report/index.html`;
the full protocol is in `docs/research_log.md` D13.

## Recall-oriented Matcher profile: development and temporal check

The research sweep showed a real but modest recall/precision trade-off when
lowering MatcherAgent acceptance. The conservative D13 configuration remains
the baseline. The additional configuration in
`configs/global_appearance_recall_dev.json` is experimental and is not selected
as the default.

| Evaluation interval | Profile | Correct / incorrect / unknown frame links | Precision | Recall | Same / different / unknown identity pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| D13, 3 cameras, 151 frames (development sweep) | Frozen .58070245 / .05 | 172 / 4 / 60 | 97.73% | 12.47% | 21 / 0 / 9 |
| D13, 3 cameras, 151 frames (development sweep) | Candidate .56 / .025 | 216 / 6 / 81 | 97.30% | 15.66% | 27 / 0 / 11 |
| Frames 160--315, C1/C2, 32 annotated instants (temporal check) | Frozen .58070245 / .05 | 32 / 0 / 2 | 100.00% | 6.75% | 3 / 0 / 1 |
| Frames 160--315, C1/C2, 32 annotated instants (temporal check) | Candidate .56 / .025 | 39 / 1 / 5 | 97.50% | 8.23% | 4 / 1 / 2 |

“Unknown” remains an abstention and is never counted as correct. Recall is
correct frame links divided by all annotated camera-pair opportunities, so it
includes detector and tracker misses. The later interval confirms an increase
in recall with a small loss of precision, but is from the same recording and
has only 32 annotated instants. It is a temporal check, not independent
person-disjoint validation. Keep the baseline for conservative use; choose the
candidate only where this measured trade-off is acceptable.

The 160--315 interval has an interactive frozen report at
`outputs/global-graph-next-c12-baseline/index.html` and a candidate report at
`outputs/global-graph-next-c12-recall-dev/index.html`. The D13 candidate report
is `outputs/global-graph-dense-c123-recall-dev-report/index.html`; these output
folders are in the task workspace. See D14 in `docs/research_log.md` for the
recall funnel, literature and run provenance.
