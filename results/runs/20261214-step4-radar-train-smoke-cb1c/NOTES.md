# Notes on run 20261214-step4-radar-train-smoke-cb1c

Added after the run, on the local copy. The run's own files are unchanged.

**A test of the code, not a result.** One seed, thirty epochs (300 steps) on the
150 keyframes of run 20261214-step4-radar-data-smoke-884f, with the learning
check the training run now makes for every seed: the boxes on a sample of
training keyframes are scored against their annotations. No validation
keyframe was read. Everything below is on those 150 training keyframes.

- This run (half precision): loss 3,935 to 15.43; mAP 0.0173, NDS 0.121.

Three checks were made beside it, from the runtime's terminal and not as
recorded runs. Their files are in `results/step4_checks/`:

- **The path from the detector's boxes to the scoring is exact.** The target
  boxes of the 150 keyframes were written through the same formatting as the
  detector's boxes and scored: mAP 0.250, NDS 0.480, mATE 0.300, mAVE 0.2523, mAOE 0.2226.
  The three error means are the floor set by the classes without a true
  positive (trailer, bicycle and traffic cone score an AP of 0 and count as an
  error of 1: 3/10, 2/8 and 2/9), so position, velocity and heading of the
  matched classes come back unchanged. The mAP is that of a detector that
  returns exactly the boxes holding a radar return.
- **Half precision changes nothing that can be seen.** The same thirty epochs in
  single precision: loss 15.38, mAP 0.0147, NDS 0.116, at 1.53 s per
  logged step against 0.89 s. Half precision is kept.
- **The network fits its own keyframes.** 200 epochs (2,000 steps) in half precision:
  loss 4.16, mAP 0.271, NDS 0.390, mATE 0.592, mAVE 0.526, mAOE 0.449. The low
  score after 300 steps is a short training, not a fault of the path.
