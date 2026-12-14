# Notes on run 20261214-step4-radar-data-432e

Added after the run, on the local copy. The run's own files are unchanged.

**The radar input of Step 4.** All ten blobs, with the reader of commit 63db109.
It took 56.0 min on the second runtime (the radar files of blobs 03 to 10 were
already on its disk from run 20261214-step4-radar-data-28ca; those of blobs 01
and 02 were fetched again).

Read from the run's files:

- 34,149 keyframes, 28,130 of training scenes and 6,019 of validation scenes;
  no keyframe without its radar files (0 sweep files missing of 1,003,215 read).
- 5,351 radar files were marked as holding no return and give no point;
  0 further returns were dropped for a value that is not finite; 0 keyframes
  are left without any return. The count of marked files equals the count of
  not-a-number rows found in the archives of run 28ca.
- The median number of returns per keyframe (six sweeps, five radars) is between
  2,405 and 2,830 across the blobs.
- Training targets: 325,327 of the 797,179 annotated training boxes that
  count in the evaluation hold at least one radar return; 434 training keyframes
  have no target. The validation info file keeps all 158,253 boxes.
- The sample of training scenes used for the learning check: 30 scenes,
  1,196 keyframes.
- The check on 400 keyframes: of 10,943 annotated boxes, 0.415 hold a return by the
  annotation's own count, 0.580 in the keyframe sweep and 0.744 in the six sweeps;
  median velocity difference 0.19 m/s rotated against 7.15 m/s not rotated;
  the reader agrees with the devkit's on 50 files.
- The augmentation test: largest difference to the framework's box operations 9.7e-06.

**Local copy**: the ten archives (`raw/radar_input/`, not tracked), the info
files and the tables are on the local disk; every output file listed in the
manifest has the recorded checksum except `log.txt`, whose last line is
written after its checksum is taken. Google Drive has no copy: the run was
carried to the local computer over the loopback link.
