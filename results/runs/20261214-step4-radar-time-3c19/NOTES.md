# Notes on run 20261214-step4-radar-time-3c19

Added after the run, on the local copy. The run's own files are unchanged.

**Stopped by hand after about two minutes; it has no result.** The timing mode
was about to train one epoch for each of the five seeds, where one epoch of
one seed is what the budget rule needs. The manifest was never closed and
still reads `running`.

The scripts were changed after this run (commit 5a446c6): the timing epoch is
trained for the first seed only. Run 20261214-step4-radar-time-3ab0 is the
timing run.
