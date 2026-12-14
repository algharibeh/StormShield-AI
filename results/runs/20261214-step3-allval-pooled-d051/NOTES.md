# Notes on run 20261214-step3-allval-pooled-d051

Added after the run, on the local copy. The run's own files are unchanged.

**Estimation, not confirmation.** This run joins the match tables of the nine
validation blobs and resamples scenes (2,000 resamples, paired, seed 20261206).
It reports three populations: all 150 validation scenes (6,019 keyframes), the
127 scenes outside blob 01 (5,105 keyframes), and blob 01 again (23 scenes). The
verdicts of the blob 01 run 20261208-step3-bevfusion-failures-77d8 were written
down as expectations in `docs/STEP3_EXTENSION.md` before any detector ran on
another blob (commit `3e72100`), but after blob 01 had been read, and the late
fusion's rows with all sensors had been seen on every scene in Step 1. Whether
the scenes outside blob 01 count as a confirmation is not decided here.

## What the run is

No detector runs in it. The match tables of blobs 02 to 10 come from run
20261213-step3-allval-passes-e392; blob 01's are the ones stored by run
20261208-step3-bevfusion-failures-77d8. Systems, failure definitions, scoring
and verdict rules are those of `docs/STEP3_PLAN.md`. The run took 90.2 min on
the runtime's two processor cores.

## Checks that passed

- **Joined tables against the devkit.** The result files of blobs 04 and 05 were
  merged and scored by the devkit in one piece; 250 point estimates from the
  joined match tables equal the devkit's, the largest difference being 4.4e-16,
  and the frame counts are equal. The devkit was not run on all nine blobs in
  one piece.
- **Blob 01 reproduced.** 36 rows of the two-part test for blob 01 have the same
  verdict as in run 20261208-step3-bevfusion-failures-77d8, and their estimates
  and interval ends are identical.
- **Late fusion without cameras** is identical to the LiDAR detector's boxes in
  every blob, so that comparison is equal by construction.
- **Local copy.** 468 of the 469 output files listed in the manifest have the
  recorded checksum. `log.txt` differs because its last line is written after
  its checksum is taken.

## What the tables say

mAP, full range (`summary/systems.csv`):

| System | All 150 scenes | 127 scenes outside blob 01 | Blob 01 |
|---|---|---|---|
| BEVFusion | 0.684 | 0.684 | 0.644 |
| BEVFusion's LiDAR-only model | 0.644 | 0.640 | 0.611 |
| CenterPoint | 0.482 | 0.472 | 0.483 |
| FCOS3D | 0.321 | 0.320 | 0.315 |
| late fusion | 0.487 | 0.477 | 0.486 |
| BEVFusion, cameras removed | 0.609 | 0.601 | 0.597 |
| BEVFusion, LiDAR removed | 0.003 | 0.004 | 0.003 |
| late fusion, cameras removed | 0.482 | 0.472 | 0.483 |
| late fusion, LiDAR removed | 0.315 | 0.313 | 0.309 |
| BEVFusion, single sweep | 0.629 | 0.628 | 0.596 |
| late fusion, single sweep | 0.402 | 0.392 | 0.408 |
| BEVFusion, exactly 25 % of points | 0.602 | 0.601 | 0.574 |
| late fusion, exactly 25 % of points | 0.377 | 0.370 | 0.377 |
| BEVFusion, earlier thinning | 0.660 | 0.661 | 0.622 |
| late fusion, earlier thinning | 0.454 | 0.444 | 0.450 |

- **Two-part test, full range.** All 22 verdicts that are not equal by
  construction (mAP and NDS) are the same on all scenes and on the scenes
  outside blob 01 as on blob 01.
- **The three thin verdicts of the blob 01 run** (mAP difference, blob 01, then
  outside blob 01). BEVFusion with cameras removed against its LiDAR-only model:
  -0.014 [-0.026, -0.001], then -0.039 [-0.045, -0.032]. Late fusion with LiDAR
  removed against FCOS3D: -0.006 [-0.009, -0.002], then -0.007 [-0.009, -0.004].
  Late fusion against CenterPoint with all sensors: +0.003 [+0.001, +0.005],
  then +0.005 [+0.004, +0.007].
- **Beyond 30 m.** 9 of 11 verdicts are the same in all three populations. The
  ones that are not: late fusion against CenterPoint; late fusion, LiDAR removed
  against FCOS3D. Each differs from zero by a thousandth or two.
- **Loss under a degraded LiDAR** (BEVFusion's change in mAP minus the late
  fusion's, outside blob 01): single sweep +0.029 [+0.019, +0.038], exactly 25 %
  +0.025 [+0.015, +0.035], earlier thinning +0.010 [+0.004, +0.015]. On blob 01
  the intervals for the single sweep and the earlier thinning included zero
  (+0.030 [-0.002, +0.071] and +0.015 [-0.006, +0.034]); here all three are
  above zero, so BEVFusion loses less.
- **Loss with a sensor removed** (same difference, outside blob 01): cameras
  -0.077 [-0.088, -0.068], LiDAR -0.517 [-0.542, -0.492]. BEVFusion loses more,
  as on blob 01.

## What to know

- One public checkpoint per system and no training, so the intervals cover the
  choice of scenes only. BEVFusion was not trained with a sensor missing. The
  two systems differ in more than the fusion level.
- The failures are applied to recorded data.
- With 150 scenes an interval can exclude zero for a difference of a few
  thousandths. Read the size, not only the verdict.
- On blob 01, CenterPoint under the single sweep and the earlier thinning is the
  earlier unseeded file; on the other blobs it is a seeded pass of the passes
  run. The radar blend weights under a degraded LiDAR were fitted on blob 01's
  training frames and applied unchanged elsewhere.
- `raw/matches` here holds blob 01's tables only. The other blobs' tables are in
  run 20261213-step3-allval-passes-e392.
- p-values are exploratory and adjusted together over the four populations
  scored (the fourth is the two-blob check). Verdicts are read from the
  intervals.
- The run was copied to the local machine over the loopback link. No copy was
  written to Google Drive.
