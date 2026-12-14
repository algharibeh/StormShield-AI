# Notes on run 20261214-step4-radar-train-smoke-6ff5

Added after the run, on the local copy. The run's own files are unchanged.

**Failed after 2.1 minutes, at the inference step.** Two epochs on 150
keyframes trained; writing the boxes stopped at the class `trailer`, which has
no annotation among those keyframes and therefore no mean height to assign.
On the full training split every class has annotations.

The log of this run also showed two things about the training itself, which
led to commit 02dc7b9:

- The first logged loss was 123,127. The framework never applies the
  head's heatmap bias (the class heads sit in a plain module list that the
  initialisation does not reach), so every cell starts at a score of one half.
  The bias is now set to -2.19 before the first iteration.
- An epoch of 10 steps took 22.4 s in single precision. The network now
  runs in half precision with the loss in single precision.

The same commit lets the box writer skip a class without a mean height and
gives every run its own work folder (this run used a shared one and would have
resumed from another run's checkpoint).
