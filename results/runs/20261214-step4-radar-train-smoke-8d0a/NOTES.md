# Notes on run 20261214-step4-radar-train-smoke-8d0a

Added after the run, on the local copy. The run's own files are unchanged.

**A test of the code, not a result.** One seed, six epochs on the 150 keyframes
of run 20261214-step4-radar-data-smoke-884f, at commit 48c3a71: the targets are
now computed on the processor (a terminal test, not kept as a file, found them
equal to those computed on the graphics card up to rounding), and the loss scale and the
gradient norm are logged with the loss. Loss 3,935 to 300.6.
