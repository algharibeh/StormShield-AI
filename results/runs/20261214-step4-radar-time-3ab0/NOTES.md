# Notes on run 20261214-step4-radar-time-3ab0

Added after the run, on the local copy. The run's own files are unchanged.

**The timing epoch, and the budget decision it gives.** One epoch of the
radar-only detector on the 28,130 training keyframes of run
20261214-step4-radar-data-432e, seed 0, batch 16, one Tesla T4, network in half
precision. The run took 32.6 min. No validation keyframe was read.

- One epoch: 1,358.5 s for 1,759 steps (0.772 s per logged step).
  Twenty epochs would take 7.55 h, twelve 4.53 h.
- **By the rule of `docs/STEP4_PLAN.md`** (twenty epochs within five hours of one
  T4 per seed; otherwise fewer, not below twelve; then half widths):
  13 epochs fit, so the five seeds are trained for **13 epochs** with the
  backbone widths unchanged. The decision was made here, before any validation
  score existed.
- The boxes on the 1,196 sampled training keyframes took 0.276 s per keyframe
  (355 boxes per keyframe at the score threshold of 0.01).
- After this one epoch, in which the learning rate only rises, the learning
  check gives mAP 0.008 and NDS 0.124 on the sampled training keyframes. It says
  the path works on the full data; it is not a measure of the detector.

**Local copy**: every output file listed in the manifest has the recorded
checksum except `log.txt`, whose last line is written after its checksum is
taken. Google Drive has no copy.
