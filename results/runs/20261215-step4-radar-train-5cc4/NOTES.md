# Notes on run 20261215-step4-radar-train-5cc4

Added after the run, on the local copy. The run's own files are unchanged.

**Stopped by hand after about ninety seconds; it has no result.** The training
cell was started again to continue run 20261214-step4-radar-train-f969 with its
fourth seed, but the run identifier field of the notebook was empty, so the
script opened this new run and began to train seed 0 a second time. It was
interrupted before the first logged iteration. The manifest was never closed
and still reads `running`.

The cell was then run with the identifier of run
20261214-step4-radar-train-f969, which is the training run of the five seeds.
