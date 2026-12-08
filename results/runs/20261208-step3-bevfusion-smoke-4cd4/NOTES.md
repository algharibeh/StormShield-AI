# Notes on run 20261208-step3-bevfusion-smoke-4cd4

Added after the run, on the local copy. The run's own files are unchanged.

**A test of the code path, not a result.** The first 120 validation keyframes
of blob 01 (3 scenes), 50 resamples, 30 timed keyframes. Three scenes cannot
carry an interval; every row of the comparison tables is marked `few_scenes`.
No number of this run is to be quoted as a finding.

What the run establishes:

- **The environment works.** spconv 2.3.6 is registered in MMDetection3D; the
  two compiled operations are the ones built by run
  20261208-step3-bevfusion-smoke-17a0 (same checksums in both manifests), so
  `built_in_this_run` is false here.
- **The public checkpoints load and give valid detections.** With all sensors,
  on these 120 keyframes: BEVFusion mAP 0.434, its LiDAR-only model 0.390, the
  pillar CenterPoint 0.323, FCOS3D 0.216. Three classes have no ground truth in
  three scenes and count as zero, so these are not comparable with published
  full-split scores.
- **Every condition runs**, including the empty point cloud and the zeroed
  camera map, and every stage of the scoring: the merge reproduces the existing
  late-fusion file in 120 of 120 keyframes, and 250 point estimates equal the
  devkit's to 2.2e-16.
- **Speed**, for planning: the twelve detector passes took 735.6 s of test loop
  in all, between 0.24 and 0.70 s per keyframe; the whole run 29.8 min.
