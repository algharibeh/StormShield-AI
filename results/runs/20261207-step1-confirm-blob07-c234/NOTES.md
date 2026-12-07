# Notes on run 20261207-step1-confirm-blob07-c234

Added after the run, on the local copy. The run's own files are unchanged.

## What the run shows

Hypothesis H1 of `docs/HYPOTHESES.md`, on blob 07 (85 scenes, 3,441 keyframes,
processed once, blend weight fixed at 0.1, nothing fitted). Every figure below
is read from `summary/primary_hypotheses.csv` and `summary/comparisons.csv`.

| Velocity error beyond 30 m (mAVE, classes present) | m/s |
| --- | --- |
| LiDAR + camera | 0.3412 |
| LiDAR + camera + radar velocity | 0.3335 |
| Difference | -0.0077 (-2.2 %) |
| 95 % interval of the difference | -0.0173 to -0.0011 |
| Share of the 2,000 resamples below zero | 98.7 % |
| Two-sided p-value, resampled differences centred on zero | 0.063 |

**By the rule declared before the run, H1 is confirmed:** the 95 % interval of
the difference lies below zero.

## How strong the result is

1. **It is marginal.** The p-value that the same page defines is 0.063, above
   the 0.05 level. The interval and the p-value disagree because the resampled
   differences are skewed towards larger reductions: the percentile interval
   follows the skew, the centred p-value does not. The declared decision rule
   is the interval, so the verdict stands, and the p-value is reported with it.
2. **The effect is about a third of the estimate on the validation scenes**
   (run 20261206-step1-bootstrap-137e: -0.0249 m/s, -6.0 %, 150 scenes). The
   85 scenes here belong to the training split of both detectors. The LiDAR
   detector's velocities are better on scenes it was trained on (0.341 m/s
   against 0.414 m/s without radar), which leaves radar less to correct. The
   size of the effect here is not an estimate of its size on new scenes.
3. **No single class carries it.** Beyond 30 m the error falls for car, truck,
   bus, trailer, motorcycle and bicycle, and no class interval lies below zero.
   It rises slightly for pedestrian (+0.0046 m/s, interval +0.0018 to +0.0069)
   and construction vehicle (+0.0046 m/s, interval +0.0015 to +0.0112). These
   per-class figures are exploratory.
4. **Detection is unchanged**, as designed: mAP is identical with and without
   radar velocity in all 2,000 resamples, at both ranges.
5. **At all ranges** the difference is -0.0047 m/s (interval -0.0102 to
   +0.0002, p 0.081). This comparison is exploratory.

## Checks

- The point estimates agree with the devkit summaries of the same run on 60
  values; the largest absolute difference is 2.2e-16, and the frame counts are
  equal.
- The closed-form resampling agrees with explicitly repeated scenes to 6.0e-15
  on the check draws.
- The scripts are at commit 2903878, which was pushed before blob 07 was
  downloaded. `docs/HYPOTHESES.md` was committed before that, at f203842.
- `log.txt` is 104 bytes longer than the manifest records: the closing line is
  written after the manifest is sealed. The other 23 outputs match their
  checksums.

## Storage

The run folder was written on the Colab runtime and copied to the local
computer. Google Drive was not connected, so there is no copy there.
