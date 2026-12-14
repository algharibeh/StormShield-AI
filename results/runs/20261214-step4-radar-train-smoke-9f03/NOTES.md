# Notes on run 20261214-step4-radar-train-smoke-9f03

Added after the run, on the local copy. The run's own files are unchanged.

**A test of the code, not a result.** The first training run that went through:
two seeds, four epochs each on 150 keyframes of blob 05 (run
20261214-step4-radar-data-smoke-884f), then the boxes on the same keyframes.
No validation keyframe exists in that material and none was read.

- Half precision with the loss in single precision, the heatmap bias set at the
  start, targets computed on the graphics card. Median logged time per step
  1.28 s (seed 0) with the data conversion running on the same machine.
- The two seeds differ from the first step (loss 3,935 and 1,191); the later
  runs with seed 0 start at the same value to four digits.
- The logged loss starts in the thousands. That is the heatmap loss of class
  groups with no target in a batch, which the framework sums without a divisor;
  it falls as soon as the scores of empty cells go down.
