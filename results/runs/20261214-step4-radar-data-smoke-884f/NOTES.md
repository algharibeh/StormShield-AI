# Notes on run 20261214-step4-radar-data-smoke-884f

Added after the run, on the local copy. The run's own files are unchanged.

**A test of the code, not a result.** The data stage of `scripts/step4_run.py`
on the first 150 keyframes of blob 05: the radar files are fetched, the input of
each keyframe is written (the returns of the keyframe and of the five sweeps
before it, in the keyframe's LiDAR frame), the info files are written and the
input is checked. It took 12.8 min.

What it showed:

- The check on 400 keyframes of the fetched blob: of 12,692 annotated boxes,
  0.441 hold a radar return by the annotation's own count,
  0.600 hold one in the keyframe sweep as read here and
  0.767 in the six sweeps.
- The velocity columns are in the right frame: for returns inside moving boxes
  the median difference to the box velocity along the line of sight is
  0.21 m/s after rotation into the LiDAR frame and
  8.94 m/s without it.
- The reader gives the same values as the devkit's on 50 files.
- The augmentation test (200 random cases): points and boxes stay together
  under flip, rotation and scaling, positions and velocities both; the largest
  difference to the framework's own box operations is 9.7e-06.
- Info files: 150 training keyframes, 0 validation keyframes (blob 05 was cut to
  its first keyframes, all of them training scenes).

Its info files and radar inputs were the material of the training tests
(runs `...train-smoke-*`). The reader of this run still kept the single
not-a-number point of a radar file marked as empty (see the notes on run
20261214-step4-radar-data-28ca); the inputs of this run are test material only.

**Local copy**: every output file listed in the manifest has the recorded
checksum except `log.txt`, whose last line is written after its checksum is
taken.
