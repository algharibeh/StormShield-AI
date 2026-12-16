# Notes on run 20261216-step4-fusion-smoke-df4a

Added after the run, on the local copy. The run's own files are unchanged.

**Stopped by hand; it has no result.** This was the first test of the scoring
stage on the runtime: the first 20 validation keyframes of blob 05, 50
resamples. The 71 result files of the blob were merged, checked against the
devkit and matched. The run then stopped advancing in the matching of the
training sample, with 1 of its 5 files matched and the last line of the log
written 14 minutes after the start. The runtime's kernel log, read at the
time and not kept as a file, showed that one of the two matching processes had
been ended for want of memory; the pool of processes waited for it without
end. The cell was stopped. The manifest was never closed and still reads
`running`.

Cause: each matching process is forked from one that holds the nuScenes
tables, and a garbage collection in the forked process touches every object of
those tables, so the memory the two had shared was copied. The scripts were
changed so that the tables are frozen before the fork, and the test was
repeated as run 20261216-step4-fusion-smoke-cae0.
