# Notes on run 20261214-step4-radar-train-f969

Added after the run, on the local copy. The run's own files are unchanged.

**The radar-only detector of Step 4, five seeds.** CenterPoint with pillars at radar scale (6,400,838 parameters), trained from random initialisation on the 28,130 training keyframes of run 20261214-step4-radar-data-432e, 13 epochs of 1,759 steps at batch 16, network in half precision, on one Tesla T4. Each seed's last-epoch weights were then run once on the 6,019 validation keyframes and on the 1,196 sampled training keyframes. No validation box was scored in this run, and none was scored anywhere before all five seeds existed.

Read from the run's files:

| Seed | Loss, first to last logged | Minutes per epoch | Logged points with a gradient norm that is not finite | Validation boxes | Median per keyframe | Learning check: mAP | NDS | mATE | mAVE |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 63.70 to 14.27 | 22.6 | 7 of 455 | 2,068,787 | 346 | 0.123 | 0.332 | 0.598 | 0.414 |
| 1 | 38.09 to 14.20 | 22.4 | 9 of 455 | 2,050,102 | 343 | 0.123 | 0.327 | 0.607 | 0.407 |
| 2 | 45.45 to 14.28 | 22.9 | 9 of 455 | 2,057,837 | 345 | 0.113 | 0.324 | 0.617 | 0.417 |
| 3 | 56.15 to 14.17 | 21.9 | 8 of 457 | 2,049,647 | 343 | 0.123 | 0.339 | 0.603 | 0.408 |
| 4 | 39.09 to 14.06 | 21.9 | 7 of 455 | 2,052,654 | 344 | 0.124 | 0.333 | 0.605 | 0.404 |

- The learning check is the devkit's score of each seed's boxes on the 1,196 sampled training keyframes: mAP 0.113 to 0.124, NDS 0.324 to 0.339 over the seeds. It says that each seed learned; it is not a result of Step 4.
- A training stops on a loss that is not finite, and none did. At a logged point whose gradient norm is not finite, the half-precision scaler skips the step and lowers its scale. The count is 7 to 9 of about 455 logged points per seed.
- Boxes are kept down to a score of 0.01; the pass over the validation keyframes took 22 to 26 min per seed.
- The five files of weights have five different checksums (in the manifest).

**The run was made in three calls on two runtimes, and the manifest shows the first call only in two fields.**

- First call: seeds 0, 1 and 2, 999.1 min, closed as completed.
- Second call, same runtime: seed 3. The runtime reached the service's time limit after the ninth epoch (205 min into the call), so this call was never closed and its time is not in the run's duration. Every epoch's checkpoint had been copied to the local computer as it was written.
- Third call, a new runtime: the radar input was unpacked again from the data run's archives, the ninth checkpoint of seed 3 was put back, and the training resumed at epoch 10 (4 epochs, 88 min). Seed 4 was then trained in full. The call took 440.5 min.
- Before seed 3 started, the resumption had been tested on 800 training keyframes: a training of six epochs was stopped after the third and called again; the second call resumed at epoch 4 and the learning rate followed the schedule to its end (`results/step4_checks/resume_test_800_keyframes.txt`). At the resumption of seed 3 the log continues at epoch 10, with the learning rate below its last logged value of epoch 9 and the loss at the same level. Its learning check gives mAP 0.123, inside the range of the other four seeds (0.113 to 0.124), and NDS 0.339, above theirs (0.324 to 0.333).
- `seeds` in the manifest reads [0, 1, 2] and `scripts.commit` reads 5a446c6: both were written by the first call. The run holds five seeds. The third call ran the scripts at commit 74cc941, which differs from 5a446c6 only in how the training record reads the starting epoch of a resumed training; the network, the data path and the schedule are the same.
- `duration_min` (1439.6) is the sum of the first and third calls. `training.csv` gives for seed 3 the time and the epochs of the third call only (4 epochs); its loss columns cover all 13 epochs.

**Local copy**: every output file listed in the manifest has the recorded checksum except `log.txt`, whose last line is written after its checksum is taken. The weights and the box files (`raw/`, not tracked) are on the local disk. Google Drive has no copy: the run was carried to the local computer over the loopback link.
