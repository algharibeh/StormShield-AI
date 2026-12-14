# Notes on run 20261214-step4-radar-time-ec30

Added after the run, on the local copy. The run's own files are unchanged.

**Failed after 0.7 minutes, before the first training step.** With one epoch
the second phase of the one-cycle schedule has no length and the scheduler
refuses it. No model was trained.

The scripts were changed after this run (commit 848cc2b): a one-epoch run keeps
only the rising phase.
