# Primary hypotheses and how they are tested

Part of the StormShield-AI project. This page states, before any further data is
processed, which claims about radar are tested as primary hypotheses, on which
frames, with which metric and with which test. The commit that adds this page
is its timestamp.

## What has already been seen

The nine nuScenes trainval blobs that hold validation scenes (150 scenes, 6,019
keyframes) have been evaluated, and their results were read before this page
was written. A hypothesis declared now and tested on those frames is therefore
not a confirmatory test. Everything computed on them is reported as
**estimation**: an estimate, a 95 % interval and a p-value, labelled as such.

## The systems compared

Both systems use the same two public pretrained detectors, unchanged.

- **L+C**: LiDAR boxes (CenterPoint) merged with camera boxes (FCOS3D).
- **L+C+Rv**: the same boxes, with each box's velocity blended with the
  velocity of the radar returns that fall on it, at the fixed weight 0.1 for
  LiDAR boxes that every blob fitted on its training frames.

Radar velocity fusion does not add, remove or re-score a box.

## The three primary hypotheses

The metric is the nuScenes mean velocity error (mAVE, m/s, true positives at
the 2 m matching threshold) for objects at least 30 m from the vehicle,
averaged over the classes that have at least 20 ground-truth boxes in the
frames evaluated. The quantity tested is the difference L+C+Rv minus L+C on the
same frames.

| | Hypothesis | Frames |
| --- | --- | --- |
| H1 | Radar velocity lowers the velocity error of LiDAR + camera beyond 30 m | all validation scenes |
| H2 | It does so at night | validation scenes described as night |
| H3 | It does so in rain | validation scenes described as rain |

Every other comparison, slice and metric is exploratory.

## The test

Scenes are resampled with replacement, because the keyframes of one 20 s scene
are not independent. Each resample re-computes the metric for both systems on
the same scenes, exactly as the devkit computes it. The interval is the
2.5th to 97.5th percentile of the resampled differences. The p-value is
two-sided, from the resampled differences centred on zero. Significance level
0.05. The three primary p-values are adjusted by Holm's method; exploratory
p-values are adjusted together by the Benjamini-Hochberg method. The code is
`scripts/bootstrap_ci.py`.

## Confirmation

Blob 07 (85 scenes, 3,441 keyframes) has not been processed. It holds no night
scene and no rain scene, so it can confirm **H1 only**. It is processed once,
after this page is committed, with the blend weight fixed at 0.1 and nothing
refitted, and analysed with the same script, the same number of resamples and
the same seed rule. H1 is confirmed if the 95 % interval of the difference lies
below zero.

Two limits are stated with that result. All 85 scenes belong to the training
split of the two detectors, so the detectors have seen them, and the size of
the effect there is not an estimate of its size on new scenes. And one blob of
daytime Boston scenes is not the whole validation distribution.

H2 and H3 cannot be confirmed on nuScenes with these detectors: every night and
rain validation scene has already been evaluated. Their estimates are reported
with intervals, and their confirmation is left to a second dataset.
