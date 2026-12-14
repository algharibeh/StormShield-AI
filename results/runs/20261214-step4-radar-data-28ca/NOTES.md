# Notes on run 20261214-step4-radar-data-28ca

Added after the run, on the local copy. The run's own files are unchanged.

**Failed at its last step, after 106.8 min. Its radar inputs are not used.**

What happened:

- The run started on one runtime. While blob 03 was being converted, a test
  that loads the nuScenes tables was started beside it by hand; the machine ran
  out of memory and stopped answering. The run was resumed under the same
  identifier on a second runtime, from the archives of blobs 01 and 02 that had
  already reached the local computer. That is why the manifest has a resume
  entry and the log two starts.
- All ten blobs were then converted and archived. The check that follows
  compares the reader with the devkit's on fifty files and stopped at
  `samples/RADAR_FRONT_RIGHT/n015-2018-07-16-11-49-16+0800__RADAR_FRONT_RIGHT__1531713383451254.pcd`:
  the reader returned one point, the devkit none.

The cause: nuScenes marks a radar file with no return by one point whose
coordinates are not a number, and the devkit returns an empty cloud for it.
The reader kept the point. Counted on the archives of this run
(`results/step4_checks/non_finite_returns_in_run_28ca.json`): 1,867 of
34,149 keyframes hold at least one such row, 5,351 of 86,988,862 returns.
In the training tests such a row did no harm, because a point whose position
is not a number fails the range test of the voxeliser; none of the tests saw a
loss that was not finite.

The scripts were changed after this run (commit 63db109): the reader returns
no point for a file marked as empty, the conversion drops any return with a
value that is not finite, and both are counted per keyframe and per blob. Run
20261214-step4-radar-data-432e is the conversion with that reader.

The archives of this run stay on the local disk and are not an input of any
later run.
