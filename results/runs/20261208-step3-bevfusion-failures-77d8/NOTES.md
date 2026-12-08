# Notes on run 20261208-step3-bevfusion-failures-77d8

Added after the run, on the local copy. The run's own files are unchanged.

**Estimation, not confirmation.** The 914 validation keyframes of blob 01 (23
scenes) were evaluated before this run, and the late fusion's results on them
were read before `docs/STEP3_PLAN.md` was written. Every figure of this run is
an estimate with a 95 % interval. The plan, the failure definitions and the
verdict rules were committed before the run (scripts at commit `583d6cf`).

## What the run is

Twelve detector passes on a Tesla T4 (BEVFusion and its LiDAR-only model with
all sensors and under each failure; one CenterPoint pass for the exact 25 %
thinning), the late fusion rebuilt where a sensor is removed, 25 result files
scored with the devkit and with a scene bootstrap (B = 2000), and the model
step of the two BEVFusion models timed on 300 keyframes, three passes.

## Checks that passed

- The compiled operations are the ones built by run
  20261208-step3-bevfusion-smoke-17a0 (same checksums); spconv 2.3.6 is
  registered. `built_in_this_run` is therefore false.
- Checkpoints: with all sensors, BEVFusion scores mAP 0.644 / NDS 0.691 and its
  LiDAR-only model 0.611 / 0.675 on these keyframes; the published
  full-validation scores are 0.686 / 0.714 and 0.649 / 0.696. One blob is not
  the full split; both models sit about the same distance below their
  published scores (0.042 and 0.038 in mAP).
- Inputs (20 keyframes per condition): black images have a largest pixel of 0;
  the empty cloud has no point; the single sweep leaves 22.5 % of the ten-sweep
  cloud; the exact thinning leaves 25.0 %; the earlier thinning
  (`PointSample(num_points=0.25)`) leaves between 27.1 % and 91.9 %, 57.2 % on
  average.
- Keyframes: 914 from the detectors, 914 from the late fusion, 914 in common.
- Merge: applied to the existing CenterPoint and FCOS3D boxes it reproduces the
  existing late-fusion file in 914 of 914 keyframes; with no camera boxes it
  returns the LiDAR boxes unchanged in 914 of 914.
- Scoring: 250 point estimates from the bootstrap code equal the devkit's, the
  largest difference being 4.4e-16.
- Local copy: 96 of the 97 output files listed in the manifest have the
  recorded checksum. `log.txt` differs because its last line is written after
  its checksum is taken.

## What the tables say (full range, mAP unless stated)

- **All sensors.** BEVFusion 0.644, its LiDAR-only model 0.611, CenterPoint
  0.483, FCOS3D 0.315, late fusion 0.486. BEVFusion beats each single sensor
  (+0.033 [+0.021, +0.054] over its own LiDAR-only model). The late fusion
  beats FCOS3D and beats CenterPoint by +0.003 [+0.001, +0.005] in mAP; in NDS
  no difference from CenterPoint is shown.
- **Cameras removed.** BEVFusion with black images 0.597, which is 0.014 below
  its LiDAR-only model [−0.026, −0.001]: worse by the rule, by a small margin.
  With the camera map zeroed it is 0.034 below [−0.047, −0.021]. Both remain
  above CenterPoint. The late fusion equals CenterPoint by construction.
- **LiDAR removed.** BEVFusion 0.003; FCOS3D alone 0.315. The late fusion
  0.309, which is 0.006 below FCOS3D [−0.009, −0.002]: worse by the rule, by a
  small margin (the merge still removes duplicate camera boxes).
- **Degraded LiDAR.** Single sweep: BEVFusion 0.596, late fusion 0.408. Exact
  25 %: BEVFusion 0.574, late fusion 0.377. BEVFusion loses less mAP than the
  late fusion at exact 25 % (difference of losses +0.040 [+0.003, +0.069]); for
  the single sweep and the earlier thinning the interval includes zero.
- **Radar velocity** in the late fusion lowers mAVE on a single sweep by 0.182
  [−0.297, −0.037]; no other difference is shown.
- **Model step, Tesla T4, batch 1.** BEVFusion: median 544 ms, 95th percentile
  658 ms, peak allocated 2,231 MB, 40.8 M parameters. Its LiDAR-only model:
  314 ms, 341 ms, 610 MB, 8.3 M.

## What the run does not show

- One blob, 23 scenes (12 in Singapore, 11 in Boston), none described as night
  or rain. The intervals are wide and the verdicts that rest on a margin of a
  few thousandths (cameras removed for BEVFusion, LiDAR removed for the late
  fusion, the late fusion against CenterPoint) would need the full validation
  split to be settled.
- Public checkpoints only. BEVFusion was not trained with sensor dropout; its
  collapse without LiDAR describes this checkpoint, not the architecture.
  Removing the LiDAR also empties the depth input of its camera branch.
- BEVFusion and the late fusion differ in more than the fusion level (voxels
  against pillars, different heads, different camera networks). A difference
  between them is a difference between two complete systems.
- The existing late-fusion files under a degraded LiDAR were made without a
  fixed seed: under the single sweep and the earlier thinning the two fusions
  see the same kind of degradation, not the same draw.
- No camera-only BEVFusion is published. Its camera reference is FCOS3D, from
  the other family.
