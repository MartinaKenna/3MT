# Real-data integration plan

Latest user authorization: advance and finish the application, retaining the 3MT
architecture and never pushing. Detector optimization stays paused.

1. Retrieve 32 consecutive annotated instants (0..155, step 5) from the official
   WILDTRACK archive, cameras 1 and 2. Filenames refer to the 10 fps extracted
   stream; this subset is 2 fps, not 60 fps video. Check archive CRC and save hashes.
2. Run the existing YOLO person detector and a separate BoT-SORT state per camera.
   Keep local track IDs scoped to the camera. Export real box trajectories and
   diagnostics, with GT in the evaluator only.
3. Obtain per-person silhouettes from a separate segmentation adapter, associate
   masks to detected boxes, normalize and save track-local evidence. Missing or
   contaminated evidence must be explicit rather than filled with invented data.
4. Support a classical silhouette-aggregation baseline for exercising real-data
   embedding exchange, clearly named and distinguished from learned GaitSet.
   A real trained gait network requires a verified compatible checkpoint and
   preprocessing. Do not label an untrained network or a generic descriptor GaitSet.
5. Camera agents compare track evidence, with configurable temporal/geometric gates.
   One Matcher compares uncertain sequence evidence and publishes results. One
   Observer persists camera-authored beliefs and provisional identity views.
6. Produce an offline two-camera viewer with frame playback, local/global hypothesis
   labels, tracks, silhouettes and evaluation summaries. Add tests and record measured
   results and limitations. Functioning integration does not establish recognition
   accuracy, novelty or publication readiness.

The report does not define segmentation, checkpoint choice, time gates, quality
thresholds or conflict recovery. Those are explicit prototype assumptions, stored
as configuration. BoT-SORT ReID is initially off; camera motion compensation is off
for these static, already rectified cameras. Track-buffer length is in processed
frames in installed Ultralytics 8.4.155; at 2 fps, four frames correspond to two seconds.

Sources checked: [EPFL dataset](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/),
[GaitSet authors](https://github.com/AbnerHqC/GaitSet), and installed Ultralytics
tracker code. The GaitSet authors' OU-MVLP checkpoint link did not resolve through
the web reader; this does not establish that the checkpoint itself is unavailable.
