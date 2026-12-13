# Step 3 on all validation scenes: what is run, what has been seen, what is expected

Part of the StormShield-AI project. Step 3 (`docs/STEP3_PLAN.md`) compared a feature-level
fusion with the late fusion under the same sensor failures on the validation keyframes of
one nuScenes blob. This page states, before any detector runs on the other blobs, how that
comparison is extended to the whole validation split, what has been seen before, and what
the earlier result leads one to expect. The commit that adds this page is its timestamp.

The systems, the failure definitions, the comparisons, the scoring and the verdict rules
are those of `docs/STEP3_PLAN.md`. None of them is changed here.

## What is extended

The blob 01 run (`20261208-step3-bevfusion-failures-77d8`) covered 914 keyframes in
23 scenes. Validation scenes are spread over nine of the ten trainval blobs. The
extension runs the same failure matrix on the other eight (blobs 02, 03, 04, 05, 06, 08, 09, 10:
5,105 keyframes in 127 scenes), so that every comparison can be read on the official
validation split: 6,019 keyframes in 150 scenes.

## What differs from the blob 01 run

A runtime holds one blob at a time, so the work is split (`scripts/step3_all_run.py`).

- **Per blob, then pooled.** For each blob the detector passes are run, the late-fusion
  files are built, every file is scored with the devkit and the devkit's matching is
  stored. The match of a box depends only on its own keyframe, so the match tables of the
  blobs are joined system by system, and scenes are resampled over the whole population
  (2,000 resamples, the seed rule of Step 1), not within blobs.
- **CenterPoint under a degraded LiDAR.** On blob 01 the CenterPoint and late-fusion files
  for the single sweep and for the earlier thinning already existed and were made without
  a fixed seed. No such files exist for the other blobs. There, CenterPoint is run under
  both conditions with the seed of this step, and the late fusion is built from its boxes
  and FCOS3D's with the same merge. Blob 01 keeps the files it was scored with.
- **Radar velocity under a degraded LiDAR.** On blob 01 the blend weight was fitted on that
  blob's training frames: 0.8 for the single sweep, 0.1 for the earlier thinning. On the
  other blobs these two weights are applied as they are (`scripts/fuse_fixed.py`); nothing
  is fitted. As on blob 01, there is no radar file for the exact 25 % thinning.
- **Existing late-fusion files.** With all sensors, the CenterPoint, FCOS3D and late-fusion
  files of every blob exist and are used unchanged. Those of blob 10 come from the archive
  in which it was fused together with blob 01.
- **Checks.** The check of BEVFusion's LiDAR-only model against CenterPoint (at least 0.8
  times its mAP) is applied on every blob, and once more after the first two passes of a
  run. The merge is checked against the existing late-fusion file on every blob. Every
  point estimate of the bootstrap code is compared with the devkit per blob. The devkit is
  not run on files that hold all 6,019 keyframes, which do not fit in the memory of
  the runtime; instead the joined tables of two blobs are compared with the devkit on one
  file that holds both.
- **Not repeated.** The input audit runs on the first blob of each run of passes. The
  timing of the model step is not repeated.

## What has already been seen

- **Blob 01.** Every result of this step.
- **The late fusion with all sensors, on every blob.** The CenterPoint, FCOS3D and
  late-fusion files of all nine blobs have been evaluated before, and a scene bootstrap
  over all 150 validation scenes (run `20261206-step1-bootstrap-137e`) already gave
  late fusion minus CenterPoint: mAP +0.0049 [+0.0038, +0.0064], NDS +0.0001 [−0.0005, +0.0009]; and late fusion minus
  FCOS3D: mAP +0.165 [+0.147, +0.183]. These rows are computed again here from the same files and must
  come out the same. They are not new.
- **Not seen before, on any blob but 01.** Any BEVFusion detection; any detector under a
  failure; the late fusion with a sensor removed or the LiDAR degraded.

## What is reported

1. **All validation scenes**: 150 scenes, 6,019 keyframes. This population contains blob 01.
2. **The scenes outside blob 01**: 127 scenes, 5,105 keyframes. Blob 01 produced the
   expectations below, so these are the scenes on which they had not been seen.

Blob 01 is computed a third time from its stored match tables and must reproduce the
earlier run.

Every figure is an estimate with a 95 % interval. This page does not decide whether
agreement on the second population counts as a confirmation. Three things bear on that
decision: the expectations were written after the blob 01 results were read and are the
blob 01 verdicts themselves, not hypotheses fixed before any data; the late-fusion rows
with all sensors have been seen on all scenes; and the detectors are public checkpoints
trained on the nuScenes training split.

## What the blob 01 result leads one to expect

The two-part test, full range. A difference is fusion minus single sensor on blob 01, with
its 95 % interval. A verdict *holds* in a population when the same rule gives the same
verdict there; otherwise it has *moved*, and the report says to what.

| Part | Fusion | Against | mAP difference on blob 01 | NDS difference on blob 01 | Verdict on blob 01 | Expected |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | BEVFusion | BEVFusion's LiDAR-only model | +0.033 [+0.021, +0.054] | +0.017 [+0.011, +0.027] | beats it | the same verdict |
| 1 | BEVFusion | FCOS3D | +0.328 [+0.280, +0.410] | +0.285 [+0.241, +0.335] | beats it | the same verdict |
| 1 | BEVFusion | CenterPoint | +0.160 [+0.123, +0.203] | +0.113 [+0.079, +0.138] | beats it | the same verdict |
| 1 | late fusion | CenterPoint | +0.003 [+0.001, +0.005] | +0.001 [−0.001, +0.003] | beats it (mAP); no difference shown (NDS) | the same verdict (seen before on all scenes, see above) |
| 1 | late fusion | FCOS3D | +0.171 [+0.124, +0.244] | +0.173 [+0.137, +0.223] | beats it | the same verdict (seen before on all scenes, see above) |
| 2 | BEVFusion, cameras removed | BEVFusion's LiDAR-only model | −0.014 [−0.026, −0.001] | −0.009 [−0.017, −0.001] | worse | the same verdict |
| 2 | BEVFusion, camera map zeroed, cameras removed | BEVFusion's LiDAR-only model | −0.034 [−0.047, −0.021] | −0.017 [−0.025, −0.010] | worse | the same verdict |
| 2 | BEVFusion, cameras removed | CenterPoint | +0.114 [+0.075, +0.158] | +0.088 [+0.053, +0.115] | better | the same verdict |
| 2 | BEVFusion, camera map zeroed, cameras removed | CenterPoint | +0.093 [+0.056, +0.134] | +0.080 [+0.043, +0.105] | better | the same verdict |
| 2 | late fusion, cameras removed | CenterPoint | 0 | 0 | equal by construction | equal by construction on every blob |
| 2 | BEVFusion, LiDAR removed | FCOS3D | −0.312 [−0.355, −0.281] | −0.363 [−0.398, −0.314] | worse | the same verdict |
| 2 | late fusion, LiDAR removed | FCOS3D | −0.006 [−0.009, −0.002] | −0.003 [−0.004, −0.001] | worse | the same verdict |

Three of these verdicts rest on a few thousandths of mAP over 23 scenes: BEVFusion
with black images against its LiDAR-only model, the late fusion without LiDAR against
FCOS3D, and the late fusion against CenterPoint. They are the ones most likely to move.

Beside the two-part test, on blob 01 and full range:

| Quantity | Blob 01 | Reading |
| --- | --- | --- |
| change in mAP of BEVFusion minus change in mAP of the late fusion, cameras removed | −0.043 [−0.067, −0.030] | interval below zero |
| change in mAP of BEVFusion minus change in mAP of the late fusion, LiDAR removed | −0.463 [−0.534, −0.408] | interval below zero |
| change in mAP of BEVFusion minus change in mAP of the late fusion, single sweep | +0.030 [−0.002, +0.071] | interval includes zero |
| change in mAP of BEVFusion minus change in mAP of the late fusion, earlier thinning | +0.015 [−0.006, +0.034] | interval includes zero |
| change in mAP of BEVFusion minus change in mAP of the late fusion, thinned to 25 % | +0.040 [+0.003, +0.069] | interval above zero |
| late fusion minus CenterPoint, both under single sweep, mAP | +0.006 [+0.004, +0.008] | interval above zero |
| BEVFusion minus BEVFusion's LiDAR-only model, both under single sweep, mAP | +0.065 [+0.050, +0.091] | interval above zero |
| late fusion minus CenterPoint, both under earlier thinning, mAP | +0.004 [+0.002, +0.006] | interval above zero |
| BEVFusion minus BEVFusion's LiDAR-only model, both under earlier thinning, mAP | +0.041 [+0.025, +0.065] | interval above zero |
| late fusion minus CenterPoint, both under thinned to 25 %, mAP | +0.008 [+0.006, +0.011] | interval above zero |
| BEVFusion minus BEVFusion's LiDAR-only model, both under thinned to 25 %, mAP | +0.080 [+0.054, +0.108] | interval above zero |
| velocity error of the late fusion with radar velocity minus without, all sensors (m/s) | +0.001 [−0.024, +0.025] | interval includes zero |
| velocity error of the late fusion with radar velocity minus without, single sweep (m/s) | −0.182 [−0.297, −0.037] | interval below zero |
| velocity error of the late fusion with radar velocity minus without, earlier thinning (m/s) | +0.002 [−0.020, +0.040] | interval includes zero |

The same sign of interval is expected for each. The weakest of these is the exact 25 %
thinning, where the interval for the difference of the two losses ends close to zero.

One check has an outside reference. With all sensors BEVFusion scored mAP 0.644
and NDS 0.691 on blob 01 and its LiDAR-only model 0.611 and 0.675.
The published scores on the full validation split are 0.686 / 0.714 and 0.649 / 0.696. On
all 6,019 keyframes this run should come close to the published figures; the sweeps
added to each keyframe are drawn at random, so exact equality is not expected.

## Limits that the extension does not remove

- Public checkpoints, one per detector, none trained with sensor dropout.
- Two complete systems are compared, not two fusion levels.
- Clean, complete failures only.
- Under the single sweep and the earlier thinning the two fusions see the same kind of
  degradation, not the same draw; on blob 01 the late-fusion draw was unseeded.
- The radar weights under a degraded LiDAR come from one blob.
