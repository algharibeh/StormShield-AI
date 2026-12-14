# Step 4: a radar-only detector, and the fusion of three sets of boxes

Part of the StormShield-AI project. This page states, before anything is
trained, what is trained and on which data, how the three sets of boxes are
merged, which comparisons are computed, what is expected of them and how a
verdict is read. The commit that adds this page is its timestamp.

## What is asked

Radar has entered the late fusion as a cue so far: the velocity of the radar
returns that fall on a box is blended into that box. Radar has not produced a
box of its own. The matrix of sensor configurations asks for seven: each sensor
alone, each pair and all three, as box-level fusions of independent detectors.
"Radar alone" does not exist, and the three configurations with radar exist
only in the cue form.

This step trains a radar-only detector with five seeds, merges its boxes with
those of the LiDAR detector (CenterPoint) and the camera detector (FCOS3D), and
asks three questions.

1. How good is a radar-only detector on nuScenes, and how much does it vary
   from one training seed to the next?
2. What does a third set of boxes add to the camera, to the LiDAR and to both,
   with all sensors working and with a sensor missing or degraded?
3. Is radar worth more to the fusion as a detector than as a velocity cue?

## What has been seen, and what the earlier steps change here

The 150 validation scenes (6,019 keyframes) have been evaluated for both
detectors, for their merge, for the radar cue (Step 1) and under sensor
failures (Step 3). The radar detector's boxes have not been seen: it does not
exist yet. Every result of this step is reported as **estimation**. The
expectations below are written before training, after the earlier results were
read. No result of this step is called a confirmation here.

Four results of the earlier steps shape this one.

- **A box-level merge adds little accuracy.** On all 150 scenes the merge of
  LiDAR and camera boxes beats the LiDAR detector by +0.005 mAP
  [+0.004, +0.006], and by nothing in NDS. A third, weaker detector merged the
  same way is not expected to raise mAP. The step therefore reads sizes, not
  only verdicts.
- **What the late fusion showed was a fallback.** With the LiDAR removed it kept
  0.315 mAP where the feature-level fusion kept 0.003, and the camera detector
  alone scored 0.321. The cells with a sensor missing are therefore primary
  here: with the LiDAR gone, does camera + radar beat the camera alone?
- **Radar's cue gained most when the LiDAR was degraded.** Its gain in velocity
  error was −0.013 m/s with all sensors and −0.207 m/s on a single LiDAR sweep.
  The triple is therefore also scored under a degraded LiDAR.
- **With 150 scenes a difference of a thousandth gets a verdict.** A verdict is
  reported together with whether the difference is material (defined below).

From Step 1, on the same 150 scenes: the radar cue lowers the velocity error of
camera boxes from 1.079 to 0.750 m/s (−0.329 [−0.422, −0.252]) and raises their
NDS by +0.025 [+0.012, +0.033]; on LiDAR boxes it lowers the velocity error by
0.011 m/s [0.007, 0.015]. It does not change a box's position or score.

## What radar can see

Counted from the annotations before any training: of the validation boxes the
devkit evaluates, 43 % hold at least one radar return in their keyframe and 27 %
hold at least two (the annotation field `num_radar_pts`). By class the share
with at least one return is 60 % for cars, 71 % for trucks, 76 % for buses, 70 %
for trailers, 65 % for construction vehicles, 36 % for motorcycles, 24 % for
bicycles, 25 % for barriers, 14 % for pedestrians and 11 % for traffic cones.
Beyond 30 m it is 47 % over all classes. A keyframe holds a median of 424 radar
returns over the five radars (200 after the devkit's default filters; 400
keyframes sampled). nuScenes radar measures no elevation.

A detector that sees only radar cannot be expected to find an object without a
return, so these shares bound its recall from above, roughly. They are stated
so that the detector's scores can be read against them.

## The radar input

- **Sweeps.** For each keyframe and each of the five radars, the keyframe's
  returns and those of the five sweeps before it (about 0.4 s at the radars'
  13 Hz). Each sweep is moved into the keyframe's LiDAR frame with the recorded
  ego poses, so the vehicle's own motion is removed; the motion of other objects
  is not, and the age of each return is given to the network.
- **Returns.** All returns are kept. The devkit's default filters are not
  applied; whether a return would pass them is given to the network as a flag.
- **Features per return (8).** x, y, z, radar cross-section, the two components
  of the ego-motion-compensated radial velocity (rotated into the LiDAR frame
  with the same rotation as the position), age in seconds, default-filter flag.
- **Empty keyframes.** A keyframe with no return gets one zero point at the
  origin so that the network receives an input; the number of such keyframes is
  recorded.

Radar files of all ten trainval blobs are needed (the 700 training scenes and
the 150 validation scenes). The camera and LiDAR files are not read in this
step.

## The detector

CenterPoint with pillars, the family of the late fusion's LiDAR detector, at
radar scale (MMDetection3D v1.4.0):

| | LiDAR detector (public checkpoint) | Radar detector (trained here) |
| --- | --- | --- |
| pillar size | 0.2 m | 0.8 m |
| grid over ±51.2 m | 512 × 512 | 128 × 128 |
| backbone strides | 2, 2, 2 | 1, 2, 2 |
| output cell | 0.8 m | 0.8 m |
| input features | 5 | 8 |
| head | six class groups, centre, height, size, rotation, velocity | the same |

- **Training.** From random initialisation, on the training split only. AdamW
  with the one-cycle schedule of the LiDAR detector's configuration, 20 epochs,
  batch 16. No class-balanced resampling and no pasted objects. Augmentation:
  random flips, rotation and scaling of the scene, applied to the velocity
  components as well as to the positions.
- **Targets.** Annotated boxes that hold at least one radar return in the
  keyframe. Boxes without a return are not targets; they still count in the
  evaluation.
- **Scores.** Boxes are kept down to a score of 0.01 (the LiDAR detector's
  configuration uses 0.1), so that a weak detector's precision-recall curve is
  not cut short by the threshold.
- **Height.** Radar gives no height. The detector's z-centre and height are
  replaced by the class means of the training annotations. nuScenes matches
  boxes by centre distance on the ground plane, so this does not change which
  box counts as detected; it enters the scale error.
- **Seeds.** Five seeds (0 to 4), which differ in initialisation, data order
  and augmentation. Same data, same schedule.
- **No selection on validation data.** The weights after the last epoch are
  used. Validation keyframes are scored once per seed, after training. Checks
  during development use training keyframes.

**Budget rule, fixed here.** One epoch on the training split is timed before
the five seeds start. If twenty epochs fit in five hours of one T4 per seed the
design stands. If not, the number of epochs is reduced, to no fewer than
twelve; if that is not enough, the backbone widths are halved. The change is
made once, before any validation score exists, and is recorded.

## The seven configurations

| Name | Sensors | Source |
| --- | --- | --- |
| C | camera | FCOS3D, existing files |
| L | LiDAR | CenterPoint, existing files |
| RD | radar | the detector of this step, five seeds |
| C+RD | camera + radar | merge, five seeds |
| L+RD | LiDAR + radar | merge, five seeds |
| L+C | LiDAR + camera | existing files (the late fusion measured so far) |
| L+C+RD | all three | merge, five seeds |

The cue forms measured before (C+Rv, L+Rv, L+C+Rv: the same boxes with radar
velocity blended in) are kept beside them as references. "RD" is used for the
radar detector because "R" names the cue forms in the earlier result files.

## The two merge rules

Both are fixed here. Nothing in either is fitted.

**Priority rule.** The rule of the late fusion measured so far, with radar
third in line.

1. LiDAR boxes are kept as they are.
2. A camera box is dropped when a LiDAR box of its class lies within 2.5 m;
   camera boxes suppress each other within 1 m. (Unchanged.)
3. A radar box within 2.5 m of a kept LiDAR box of its class is dropped and
   changes nothing in that box.
4. A radar box within 2.5 m of a kept camera box of its class is dropped, and
   the camera box takes from the strongest such radar box its range (the
   camera box keeps its bearing from the vehicle and moves to the radar box's
   distance) and its velocity.
5. A radar box with no LiDAR or camera box of its class within 2.5 m is kept,
   with its score; radar boxes suppress each other within 1 m.

With no radar boxes this rule returns the existing L+C file, and with no camera
boxes either it returns the LiDAR boxes.

**Weighted boxes fusion (reference).** The rule of Solovyev et al. (2021), which
averages overlapping boxes instead of discarding all but one. Its public 3D
form clusters boxes by 3D overlap. Radar boxes have an assumed height and
nuScenes matches by centre distance, so here a box joins a cluster of its class
when its centre lies within 2 m of the cluster's fused centre on the ground
plane; everything else follows the original. Boxes are visited in order of
score. A cluster's centre, size and velocity are the score-weighted means of
its members, its heading is that of its strongest member, and its score is the
mean score of its members multiplied by (number of members ÷ number of
detectors merged). All detectors have weight 1.

**Height in a merged box.** Under both rules a merged box takes its z-centre
and height from its LiDAR or camera members; a radar member contributes them
only when it is alone.

## Failure cases

| Case | What reaches the merge |
| --- | --- |
| all sensors | C, L, RD |
| LiDAR removed | C, RD: the triple becomes C+RD |
| cameras removed | L, RD: the triple becomes L+RD |
| radar removed | L, C: the triple becomes L+C |
| LiDAR on a single sweep | C, RD and the LiDAR detector's boxes on a single sweep |
| LiDAR thinned to exactly 25 % | C, RD and the LiDAR detector's boxes on the thinned cloud |

The LiDAR detector's boxes under the two degradations are those of Step 3. The
radar and camera branches do not depend on the LiDAR, so their boxes are the
same in every case.

## Scoring

As in Step 3: the official devkit configuration (`detection_cvpr_2019`), the
6,019 validation keyframes in 150 scenes, the full range and objects at least
30 m away (there, means over the classes present). Match tables are built per
blob and joined. Intervals come from a paired bootstrap over scenes (2,000
resamples, percentile 95 % interval). Slices by scene description (night, rain)
are reported and are exploratory.

**Seeds.** Every configuration with RD has five results. Reported for each:

- the mean over the five seeds, with a 95 % interval over scenes (each resample
  of scenes averages the five seeds' values);
- the lowest and highest seed, and the standard deviation across seeds.

The two sources of variation are reported side by side and are not combined
into one interval: five seeds are too few to resample.

## Comparisons

| Group | Comparison |
| --- | --- |
| radar alone | RD: mAP, NDS and the five error terms, per class, by range; seed spread |
| what the radar detector adds | (C+RD) − C; (L+RD) − L; (L+C+RD) − (L+C); both rules |
| detector against cue | (C+RD) − (C+Rv); (L+RD) − (L+Rv); (L+C+RD) − (L+C+Rv) |
| two-part test of the triple, part 1 | L+C+RD against L, against C and against RD |
| part 2, LiDAR removed | C+RD against C and against RD |
| part 2, cameras removed | L+RD against L and against RD |
| part 2, radar removed | L+C against L and against C (from Step 3) |
| degraded LiDAR | (L′+C+RD) − (L′+C) on a single sweep and at exactly 25 % |
| the two rules | weighted boxes fusion minus priority rule, per configuration |
| against the feature-level fusion | BEVFusion − (L+C+RD) with all sensors; with the LiDAR removed, BEVFusion − (C+RD) |

Metrics: mAP, NDS and velocity error (mAVE) over the full range; mAP and mAVE
over the classes present beyond 30 m. Translation error (mATE) is added for the
camera comparisons, because rule 4 moves camera boxes.

## How a verdict is read

For a difference that involves RD:

- **gain** (or **loss**) when the 95 % interval over scenes of the seed-mean
  difference lies on one side of zero **and** all five seeds give a difference
  of that sign;
- otherwise **no difference shown**.

A gain or loss is **material** when the seed-mean difference is at least 0.01
in mAP or NDS, or at least 0.02 m/s and 5 % of the baseline in mAVE or 0.02 m
and 5 % in mATE. Smaller differences are reported with their verdict and
called small. Two-part verdicts use the wording of Step 3 (*beats it*, *worse*,
*no difference shown*; *better*, *worse*, *no loss shown*) with the same
two-condition rule.

p-values are exploratory and adjusted together (Benjamini-Hochberg).

## Expectations, written before training

| | Expectation | Based on |
| --- | --- | --- |
| E1 | RD alone scores below 0.10 mAP; its best class is a vehicle class | 43 % of boxes hold a return; no height; sparse returns |
| E2 | (L+C+RD) − (L+C) shows no material gain in mAP or NDS under either rule | the LiDAR-camera merge added +0.005 mAP |
| E3 | (L+RD) − L shows no material gain in mAP, NDS or mAVE | the cue gained 0.011 m/s on LiDAR boxes |
| E4 | (C+RD) − C shows a material gain in NDS and in mAVE; this is the LiDAR-removed case | the cue gained 0.329 m/s and +0.025 NDS on camera boxes |
| E5 | (C+RD) − (C+Rv): the detector is not materially better than the cue in mAVE; it may be better in mATE, which the cue cannot change | the cue already uses the returns on the box |
| E6 | under a single LiDAR sweep, RD adds more to the triple than with all sensors | the cue's gain was sixteen times larger there |
| E7 | weighted boxes fusion scores below the priority rule in mAP for L+RD and L+C+RD | it averages a good LiDAR box with weaker boxes and rescales scores by agreement |
| E8 | with the LiDAR removed, C+RD scores far above BEVFusion | BEVFusion scored 0.003 mAP there |

E4 is the result that would matter most for a late fusion of three sensors.
E2, E3 and E7 are expectations of no gain: if they hold, the triple's case
rests on the fallback and on velocity, not on accuracy with all sensors.

## Checks before any comparison is read

- **Radar accumulation.** On keyframes with annotations: the share of
  annotated boxes that hold a return with one sweep and with six; and, for
  returns inside moving annotated boxes, the measured radial velocity against
  the annotated velocity projected on the line of sight, with and without the
  rotation into the LiDAR frame.
- **Augmentation.** A unit test that the velocity components of the points
  follow the same flips, rotation and scaling as the velocities of the boxes.
- **Learning.** The training loss falls, and the detector scores on a sample of
  training keyframes are above its validation scores.
- **Merge.** The priority rule with no radar boxes reproduces the existing L+C
  file in every keyframe; weighted boxes fusion of one detector returns its
  boxes.
- **Scoring.** Point estimates from the bootstrap code equal the devkit's on
  the same files.
- **Seeds.** The five checkpoints differ; each run records its seed.

## Cost

All runs are on one Tesla T4. Expected before measuring: the radar files of the
ten blobs take about three hours to fetch; training is timed as stated in the
budget rule, with at most five hours per seed; scoring is processor work of
several hours. The measured figures are recorded with the runs.

## Limits

- One benchmark, whose radar is sparse and measures no elevation. The result
  describes radar on nuScenes, not radar.
- One small architecture, one schedule, no tuning. A stronger radar detector
  may exist; this one is a first measurement.
- Five seeds for the radar detector only. The camera and LiDAR detectors are
  one public checkpoint each.
- The merge rules are fixed in advance and fit nothing. A learned rule is not
  part of this step.
- The failures are complete and clean, and are applied to recorded data.
- The validation scenes have been evaluated before for every system except the
  radar detector.

## References

T. Yin, X. Zhou and P. Krähenbühl, "Center-based 3D Object Detection and
Tracking," CVPR, 2021.

R. Solovyev, W. Wang and T. Gabruseva, "Weighted boxes fusion: Ensembling boxes
from different object detection models," Image and Vision Computing, 2021.

K. Yu et al., "Benchmarking the Robustness of LiDAR-Camera Fusion for 3D Object
Detection," CVPR Workshops, 2023.
