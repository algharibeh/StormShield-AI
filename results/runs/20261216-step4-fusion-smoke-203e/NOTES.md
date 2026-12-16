# Notes on run 20261216-step4-fusion-smoke-203e

Added after the run, on the local copy. The run's own files are unchanged.

**A test of the scoring stage, not a result.** The first 20 validation
keyframes of blob 05 and the training sample, 50 resamples, with the scripts
as they were for the last part of run 20261216-step4-fusion-scored-4175
(6d843a5: large blobs matched by one process, and each blob's merges in a
child process). It was run after that run had ended, on the same runtime, to
check that the two memory changes leave the numbers alone. It completed in
12.8 minutes. The 4 merge checks hold on all 20 keyframes and the 60 point
estimates compared with the devkit's differ from them by at most 2.22e-16.

Its 10 summary tables are the same, cell for cell, as those of run
20261216-step4-fusion-smoke-b0f8, the same test before the two changes
(`results/step4_checks/scoring_test_before_and_after_memory_changes.json`).

It rewrote the merged result files of blob 05 in the work folder of the
runtime with those of 20 keyframes. The work folder is not part of any run's
record; the scoring run's own files were not touched.

The radar detector's validation boxes had already been split per blob in the
work folder, and this run reused those files, so the five
`RD_seed*_val.json.gz` files of run 20261214-step4-radar-train-f969 are not in
this manifest's list of inputs.
