# Notes on run 20261213-step3-allval-smoke-6ee2

Added after the run, on the local copy. The run's own files are unchanged.

**A test of the code, not a result.** The first 60 validation keyframes of blob
05 (2 scenes), run to check the per-blob procedure of
`scripts/step3_all_run.py` end to end before the run on all eight blobs. No
figure of this run is reported anywhere.

What it showed:

- **All steps ran**: the blob was fetched (8.9 min), the validation-only
  info file built (4.5 min), 14 detector passes made (13.9 min), the radar
  blend applied to the two radar files (2.6 min) and 25 result files scored
  with the devkit on both ranges and matched (8.4 min). The run took 46.5 min.
- **Input audit** (20 keyframes per condition): black images have a largest
  pixel of 0; the empty cloud holds 0 points; a single sweep leaves 23.7 % of
  the ten-sweep cloud; the exact thinning leaves 25.0 %; the earlier thinning
  leaves between 27.1 % and 91.9 % (mean 57.2 %). On the first 20 keyframes of
  blob 01 the single sweep left 22.5 %; the other values are the same.
- **Validity check after two passes**: BEVFusion's LiDAR-only model scored mAP
  0.472 and CenterPoint 0.361 on these keyframes, so the run went on.
- **Merge**: applied to the existing CenterPoint and FCOS3D boxes it reproduces
  the existing late-fusion file in 60 of 60 keyframes; with no camera boxes it
  returns the LiDAR boxes in 60 of 60; the two radar files hold the merged
  boxes in 60 of 60 keyframes each.
- **Scoring**: 250 point estimates from the match tables equal the devkit's, the
  largest difference being 7.8e-16.
- **Local copy**: every output file listed in the manifest has the recorded
  checksum except `log.txt`, whose last line is written after its checksum is
  taken.

No script was changed after this run; the run on the eight blobs used the same
commit.
