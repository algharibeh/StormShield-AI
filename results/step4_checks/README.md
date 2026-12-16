# Step 4: checks made beside the recorded runs

Files of checks that were run from the runtime's terminal or on the local
computer while the Step 4 code was being tested. None is a result. All are on
150 training keyframes of blob 05 (run 20261214-step4-radar-data-smoke-884f)
except the count of not-a-number returns, the resumption test, the memory log and the comparison of the two scoring tests. They are described in the notes of
runs 20261214-step4-radar-train-smoke-cb1c and 20261214-step4-radar-data-28ca.

| File | What it holds |
| --- | --- |
| `ground_truth_round_trip.json` | the target boxes written through the detector's output path and scored against the annotations, with and without the assumed heights |
| `single_precision_and_long_training.json` | scores on the training keyframes after 300 steps in single precision and after 2,000 steps in half precision |
| `single_precision_300_steps.*.json`, `half_precision_2000_steps.*.json` | training record and loss curve of those two trainings |
| `non_finite_returns_in_run_28ca.json` | per blob, the keyframes and returns of run 28ca's radar inputs that held a value that is not a number |
| `resume_test_800_keyframes.txt` | the log of a training of six epochs on 800 training keyframes that was stopped after the third epoch and called again (described in the notes of run 20261214-step4-radar-train-f969) |
| `memory_during_scoring.txt` | the memory of the runtime in megabytes (total, used, free, shared, buffers and cache, available), written every 20 seconds from the second test of the scoring stage to the end of run 20261216-step4-fusion-scored-4175; times are UTC (described in the notes of that run and of the tests 20261216-step4-fusion-smoke-cae0 and -b0f8) |
| `scoring_test_before_and_after_memory_changes.json` | the summary tables of the scoring test on 20 keyframes before the two memory changes (run 20261216-step4-fusion-smoke-b0f8) and after them (run 20261216-step4-fusion-smoke-203e), compared cell by cell (described in the notes of run 20261216-step4-fusion-scored-4175) |
