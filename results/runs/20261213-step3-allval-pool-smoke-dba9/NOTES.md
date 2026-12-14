# Notes on run 20261213-step3-allval-pool-smoke-dba9

Added after the run, on the local copy. The run's own files are unchanged.

**A test of the code, not a result.** The pooling step of
`scripts/step3_all_run.py` on the match tables of blob 01 and 05:
the 914 keyframes of blob 01 from run 20261208-step3-bevfusion-failures-77d8
and the 60 keyframes of the passes test 20261213-step3-allval-smoke-6ee2,
974 keyframes in 25 scenes, 25 result files per blob, B = 50.
No figure of this run is reported anywhere: 50 replicates and 60 keyframes of a
second blob give no usable interval.

What it showed:

- The match tables of two runs join into one table per result file and
  range; the three populations (`val_all`, `val_not_blob01`, `blob01`) are
  formed by scene; the comparison and two-part-test tables are written.
- The closed-form bootstrap replicate equals the repeated-row one to 1.2e-14
  on the check draws.
- It has no devkit check on merged result files; run 20261213-step3-allval-pool-smoke-883d adds it.
- The run took 1.1 min.
- **Local copy**: every output file listed in the manifest has the recorded
  checksum except `log.txt`, whose last line is written after its checksum
  is taken.
