# Notes on run 20261216-step4-fusion-scored-4175

Added after the run, on the local copy. The run's own files are unchanged.

## What the run is

The scoring of Step 4 on all validation keyframes: the boxes of the radar
detector's five seeds (run 20261214-step4-radar-train-f969) merged with the
existing LiDAR and camera result files, under the priority rule and under
weighted boxes fusion, with all sensors and with the LiDAR on a single sweep
or thinned to exactly 25 % of its points. 71 result files per blob were
written, matched against the ground truth and resampled over scenes with
B = 2000. Nothing is trained or fitted here. The plan is `docs/STEP4_PLAN.md`.

It completed: 6019 keyframes in 150 scenes, no system missing in any of
the 10 populations. The 4 merge checks hold on every keyframe of every blob.
The 60 point estimates compared with the devkit's on blob 01 differ from them
by at most 2.22e-16, with equal frame counts, and the closed form of the
bootstrap differs from the repeated evaluation by at most 1.5e-14.
Every file equals its checksum in the manifest except `log.txt`, whose last
line is written after the checksum is taken.

## Three things that are not in the plan

- **Which boxes go at the devkit's limit of 500 boxes per keyframe.** When a
  merge exceeds it, the LiDAR and camera boxes are kept and the radar boxes
  with the lowest scores are dropped. The number dropped is in
  `summary/merge_counts.csv`.
- **A second baseline for the camera pair.** Under the priority rule camera
  boxes within 1 m of a stronger camera box of the same class are
  suppressed. The camera boxes alone under that rule are scored as
  `clean/P:C`, so that the effect of the suppression can be separated from
  the effect of the radar boxes.
- **Weighted boxes fusion is also scored for L and C without radar**
  (`clean/W:L+C` and the two degraded cases), so that a triple under that rule
  has a pair under the same rule to be compared with.

## The run was stopped and continued twice

The run was stopped by hand twice, each time right after the matching of a
blob had been logged, and called again with its identifier; a finished blob
is skipped. The log therefore holds three "started" lines. All three name the
commit of the first call, 5ce73f1, because the manifest keeps the commit it
was opened with. The clone on the runtime was at a later commit for the
second and third calls, as noted at the time:

| Call | Blobs | Scripts |
| --- | --- | --- |
| first | 01 | 5ce73f1 |
| second, 69 s after blob 01 was matched | 02 to 06 | bc67dd2 |
| third, 33 s after blob 06 was matched | 08, 09, 10, the training sample, the bootstrap and the tables | 6d843a5 |

Both changes were made to stay inside the memory of the runtime (13.0 GB)
and neither touches a formula:

- bc67dd2: a blob with more than 1,000 keyframes, and the training sample,
  are matched by one process instead of two.
- 6d843a5: the merges of a blob run in a child process, so that their memory
  is returned before the matching loads the nuScenes tables. Before this
  change the two were held together, and the memory in use grew with the
  size of the blob.

The memory in use, logged every 20 seconds
(`results/step4_checks/memory_during_scoring.txt`), reached 11.4 GB in the first
call, 11.4 GB in the second and 9.3 GB in the third, which held the largest blob.

That the changes leave the numbers alone was checked on the runtime: the test on
20 keyframes of blob 05 was run before the first change (run 20261216-step4-fusion-smoke-b0f8)
and after the second (run 20261216-step4-fusion-smoke-203e), and their 10 summary
tables are the same, cell for cell
(`results/step4_checks/scoring_test_before_and_after_memory_changes.json`).

`duration_min` in the manifest, 362.8, is the third call alone. From the
first "started" line to the end the run took 658.6 minutes.

## Time per stage

| Blob | Keyframes | Merges, min | Matching, min |
| --- | --- | --- | --- |
| 01 | 914 | 29.7 | 50.7 |
| 02 | 317 | 11.8 | 17.4 |
| 03 | 475 | 16.6 | 22.1 |
| 04 | 276 | 10.6 | 14.6 |
| 05 | 243 | 9.0 | 12.8 |
| 06 | 1,048 | 36.7 | 53.8 |
| 08 | 727 | 23.4 | 31.1 |
| 09 | 1,417 | 46.9 | 67.7 |
| 10 | 602 | 20.1 | 23.6 |

The matching figure of blob 01 includes the devkit check on that blob. The merges took 3.4 hours in all and the matching 4.9 hours. The bootstrap
took 143 minutes, of which 52 for the 71 systems on all keyframes at full
range. The local computer restarted once during the run for a system update;
the run is on the runtime and was not affected, and the copying of its files
resumed afterwards.
