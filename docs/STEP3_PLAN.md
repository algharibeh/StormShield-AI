# Step 3: a feature-level fusion under the same sensor failures as the late fusion

Part of the StormShield-AI project. This page states, before the run, which
systems are compared, how each sensor failure is applied to each of them, which
comparisons are computed and how a verdict is read from them. The commit that
adds this page is its timestamp.

## What is asked

The late fusion measured so far merges the boxes of a LiDAR detector and a
camera detector. A feature-level fusion joins the two sensors inside one
network. The question is how each of them behaves when a sensor fails, read
with the two-part test of Yu et al. (2023):

1. with all sensors working, the fusion should beat each single sensor;
2. with one sensor gone, the fusion should be no worse than the remaining
   sensor alone.

Nothing is trained. Every model is a public pretrained checkpoint.

## What has already been seen

The keyframes used here (the validation keyframes of nuScenes trainval blob 01:
914 keyframes in 23 scenes) have been evaluated before, and the late fusion's
results on them were read before this page was written. Everything computed in
this step is therefore **estimation**: an estimate, a 95 % interval and a
p-value, labelled as such. No result of this step is a confirmation.

One blob is used because the late fusion's detections under a degraded LiDAR
exist for this blob only.

## The systems

| Name | System | Source of its detections |
| --- | --- | --- |
| BF | BEVFusion, camera + LiDAR (MMDetection3D v1.4.0 project, public checkpoint) | computed in this run |
| BFL | BEVFusion's LiDAR-only model (same project, public checkpoint) | computed in this run |
| CP | CenterPoint, pillars, LiDAR only: the late fusion's LiDAR detector | existing files; one new pass for the exact 25 % thinning |
| FCOS | FCOS3D, cameras only: the late fusion's camera detector | existing file |
| LF | late fusion: CP boxes merged with FCOS boxes, LiDAR-primary | existing files; rebuilt from CP and FCOS boxes where a sensor is removed |
| LFRv | LF with radar velocity blended into the boxes | existing files |

The project publishes no camera-only BEVFusion model. A fusion therefore has
two kinds of single-sensor reference:

- **same family**: BF against BFL; LF against CP and against FCOS;
- **other family**: BF against CP and against FCOS. FCOS is the only camera
  detector in the comparison, so it is BF's camera reference throughout.

BF and CP differ in more than fusion (voxels against pillars, a different
head). A difference between BF and LF is a difference between two complete
systems, not the effect of the fusion level alone.

## How each failure is applied

A failure is one small change at a detector's input (`scripts/step3_failures.py`),
so that the same failure reaches every system.

| Condition | BEVFusion (BF, BFL) | Late fusion (LF) |
| --- | --- | --- |
| all sensors | public test pipeline, unchanged | as measured before |
| cameras removed (`cam_black`) | every pixel of the six images is 0 before normalisation; the network is unchanged | no camera boxes reach the merge. The merge keeps LiDAR boxes as they are, so the result is CP's boxes |
| cameras removed, second form (`cam_featzero`) | the camera bird's-eye-view map is zero before the fusion layer | the same as above |
| LiDAR removed (`lidar_none`) | the point cloud holds no point. The LiDAR bird's-eye-view map is zero, which is what the sparse encoder returns when no voxel is occupied; the camera branch runs, and the depth map it takes from the LiDAR points is zero | no LiDAR boxes reach the merge. The merge still removes camera boxes that duplicate each other, so the result is not identical to FCOS |
| LiDAR on a single sweep (`sw1`) | `sweeps_num` 9 → 1 in the multi-sweep loader | `sweeps_num` 9 → 1 in CP's multi-sweep loader (existing files) |
| LiDAR thinned as measured before (`thin_pilot`) | `PointSample(num_points=0.25)` after the loaders | the same transform in CP's pipeline (existing files) |
| LiDAR thinned to 25 % (`thin25`) | exactly a quarter of the aggregated points kept, uniformly at random, seeded per keyframe | the same transform in a new CP pass; LF rebuilt from those boxes and FCOS's |

Four points about these definitions.

**The earlier thinning did not keep 25 %.** In MMDetection3D v1.4.0,
`PointSample` with a fractional `num_points` draws, for each keyframe, a count
between that fraction and all of the points. The earlier "25 % of points kept"
measurement therefore kept between 25 % and 100 % per keyframe. Its numbers
stand; its label does not. This step runs both: `thin_pilot` reproduces what
was applied, so that BF can be set beside the existing LF files, and `thin25`
is the exact 25 %. The run records the fraction each one actually kept.

**Two forms of "cameras removed".** Black images are the primary form: they
are a failure at the sensor, and the network sees an input it could meet. The
zero camera map is reported beside it because it is the form in which the
camera branch delivers nothing at all; the two need not agree.

**"LiDAR removed" also removes BEVFusion's depth input.** BEVFusion's camera
branch takes the LiDAR points as a sparse depth map. With no points, that map
is empty too. This is what the failure does to this architecture and it is
left as it is.

**A single sweep is not the keyframe alone.** With `sweeps_num = 1` the loader
adds one earlier sweep to the keyframe, chosen at random among the earlier
sweeps stored for that keyframe (up to ten); the public test pipelines do not
set the loader's test mode. With all sensors the same loader takes a random
nine of those ten. Each detector pass draws its own sweeps.

## Randomness

The detector passes of this run are seeded (one seed, recorded in the manifest);
the exact thinning is seeded per keyframe from the LiDAR file name. The existing
late-fusion files under a degraded LiDAR were produced without a fixed seed.
BF and LF under `sw1` and `thin_pilot` therefore see the same kind of
degradation, not the same draw. Under `thin25`, BF, BFL and CP keep the same
number of points per keyframe.

## Checks before any comparison is read

- **Inputs.** For each condition, the data pipeline alone is run on the first
  keyframes with and without the failure, and the number of LiDAR points and
  the image statistics are recorded (`summary/condition_audit.csv`).
- **Checkpoints.** BF and BFL with all sensors are scored on the 914 keyframes
  and set beside the published full-validation scores. One blob is not the
  full split; a large gap would still show a broken build.
- **Merge.** The merge used to rebuild LF is first applied to the existing CP
  and FCOS boxes and compared with the existing LF file, box by box.
- **Scoring.** Every system's mAP, NDS and mAVE from the bootstrap code is
  compared with the official devkit run on the same file.

## Scoring

The official nuScenes devkit configuration (`detection_cvpr_2019`), on the 914
keyframes, over the full range and for objects at least 30 m away.

Over the full range all ten classes have ground truth on these keyframes, and
the two-part test is read on the devkit's mAP and NDS. Beyond 30 m three
classes have fewer than 20 ground-truth boxes (trailer, traffic cone, barrier);
there the test is read on mAP averaged over the seven classes present, and NDS
is not used for a verdict because the devkit counts an absent class as zero.
The full range is the primary reading. mAVE is reported beside both.

Intervals come from a paired bootstrap over scenes (2,000 resamples, percentile
95 % interval, two-sided p-value from the centred distribution), with the code
of Step 1. All comparisons are exploratory; p-values are adjusted together with
Benjamini-Hochberg. With 23 scenes the intervals are wide, and a comparison
that shows no difference is not evidence of no difference.

## Comparisons

| Group | Comparison |
| --- | --- |
| part 1 | all sensors: LF − CP, LF − FCOS, BF − BFL, BF − FCOS (and BF − CP, other family) |
| part 2 | cameras removed: LF − CP, BF − BFL, BF (zero camera map) − BFL (and BF − CP, other family); LiDAR removed: LF − FCOS, BF − FCOS |
| degraded LiDAR | for single sweep and both thinnings: LF − CP and BF − BFL under the same degradation; LF − FCOS and BF − FCOS (and BF − CP, other family) |
| cost of a failure | each system under a failure minus the same system with all sensors |
| feature-level against late | BF − LF and BF − LFRv under each condition |
| which loses more | (BF under a failure − BF) − (LF under the failure − LF) |
| radar velocity | LFRv − LF under each condition where both exist |

## How a verdict is read

- **Part 1** against one single sensor: *beats it* when the 95 % interval of
  (fusion − sensor) lies above zero; *worse* when it lies below zero; otherwise
  *no difference shown*.
- **Part 2**: *worse* when the 95 % interval of (fusion with a sensor gone −
  remaining sensor alone) lies below zero; *better* when it lies above zero;
  otherwise *no loss shown*.
- LF with cameras removed against CP is *equal by construction*, since the
  merge passes LiDAR boxes through unchanged. It is stated, not tested.

A fusion passes part 1 when it beats its LiDAR reference and its camera
reference, and passes part 2 for a sensor when it is not *worse* than the
remaining one. LF's references are CP and FCOS. BF's LiDAR reference is BFL;
its camera reference is FCOS, from the other family, because no camera-only
BEVFusion is published, and every verdict that rests on it says so. BF against
CP is reported beside these and does not change the verdict.

## Cost

The model step of BF and BFL is timed as in Step 2 (batch 1, same GPU type,
keyframes after a warm-up, repeated passes; median, 95th and 99th percentile,
peak GPU memory, parameter count) and set beside Step 2's figures for the late
fusion. Timings are comparable only on the same GPU model.

## Limits

- One blob: 914 keyframes in 23 scenes (12 in Singapore, 11 in Boston), none
  described as night or rain.
- Pretrained models only. No model here was trained with sensor dropout, which
  is the usual way a feature-level fusion is made robust to a missing sensor.
  The result describes these public checkpoints, not the architecture's limit.
- The failures are complete and clean (a sensor is gone, or thinned uniformly).
  Partial failures, misalignment and timing errors are not covered.
- Radar enters only the late fusion, and only through velocity.

## Reference

K. Yu et al., "Benchmarking the Robustness of LiDAR-Camera Fusion for 3D Object
Detection," CVPR Workshops, 2023.
