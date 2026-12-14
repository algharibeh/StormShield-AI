# Notes on run 20261213-step3-allval-passes-e392

Added after the run, on the local copy. The run's own files are unchanged.

**Estimation, not confirmation, and no interval here.** This run makes the
detector passes and the per-blob scoring for the 5,105 validation keyframes
(127 scenes) outside blob 01. The intervals and the two-part test are in the
pooled run 20261214-step3-allval-pooled-d051. BEVFusion had not been run on
these keyframes before; the late fusion's results on them with all sensors
had been read (Step 1). `docs/STEP3_EXTENSION.md` states what was expected
and was committed with the scripts before the run (commit `3e72100`).

## What the run is

Eight blobs in the order 05, 04, 08, 09, 06, 10, 03, 02, one at a time on
one Tesla T4: the blob is fetched, a validation-only info file is built, 14
detector passes are made
(BEVFusion with all sensors and under six conditions, its LiDAR-only model
under four, CenterPoint under three), the late-fusion files are rebuilt with
the existing merge, the radar blend is applied to the two radar files, and 25
result files are scored with the devkit on both ranges and matched. 112 passes
in all. The run took 916.5 min: 607 min of passes, 263 min of scoring, 56 min
of radar blending and 42 min building info files. Fetching took 121 min more
but ran beside the scoring of the blob before, so it adds little to the total
(blob 05 was on disk from the test run).

## Checks that passed

| Blob | Keyframes | Scenes | BEVFusion LiDAR-only mAP | CenterPoint mAP | Ratio | Merge reproduces the existing file | Largest difference from the devkit |
|---|---|---|---|---|---|---|---|
| 05 | 243 | 6 | 0.666 | 0.523 | 1.27 | 243 of 243 | 6.7e-16 |
| 04 | 276 | 7 | 0.671 | 0.502 | 1.33 | 276 of 276 | 2.2e-16 |
| 08 | 727 | 18 | 0.617 | 0.436 | 1.41 | 727 of 727 | 4.4e-16 |
| 09 | 1,417 | 35 | 0.676 | 0.505 | 1.34 | 1417 of 1417 | 2.2e-16 |
| 06 | 1,048 | 26 | 0.553 | 0.413 | 1.34 | 1048 of 1048 | 4.4e-16 |
| 10 | 602 | 15 | 0.363 | 0.245 | 1.48 | 602 of 602 | 5.6e-16 |
| 03 | 475 | 12 | 0.554 | 0.430 | 1.29 | 475 of 475 | 4.4e-16 |
| 02 | 317 | 8 | 0.653 | 0.486 | 1.34 | 317 of 317 | 4.4e-16 |

- **Validity gate.** In every blob BEVFusion's LiDAR-only model scores at
  least 0.8 times CenterPoint's mAP (ratio 1.27 to 1.48), so the sparse
  convolution weights are loaded in the right layout. spconv 2.3.6 is registered;
  the compiled operations are the ones built earlier in the same runtime.
- **Input audit** (first blob, 20 keyframes per condition): black images have
  a largest pixel of 0; the empty cloud holds 0 points; a single sweep leaves
  23.7 % of the ten-sweep cloud; the exact thinning leaves 25.0 %; the earlier
  thinning leaves between 27.1 % and 91.9 % (mean 57.2 %).
- **Merge.** Applied to the existing CenterPoint and FCOS3D boxes it
  reproduces the existing late-fusion file in every keyframe of every blob
  (5,105 of 5,105); with no camera boxes it returns the LiDAR boxes unchanged in
  every keyframe; the two radar files hold the merged boxes in every keyframe.
- **Scoring.** 2,000 point estimates from the match tables (250 per blob) equal
  the devkit's, the largest difference being 6.7e-16; frame counts all equal.
- **Local copy.** 729 of the 730 output files listed in the manifest have the
  recorded checksum. `log.txt` differs because its last line is written after
  its checksum is taken.

## What to know

- The per-blob figures above are devkit point estimates on one blob each.
  They are checks, not results; blob 10 is much harder than the others for
  every detector.
- The browser page lost its connection to the runtime once for a few minutes
  during blob 10. The run continued in the runtime and no step was repeated;
  the log has no gap.
- The runs were copied to the local machine over the loopback link. No copy
  was written to Google Drive.
