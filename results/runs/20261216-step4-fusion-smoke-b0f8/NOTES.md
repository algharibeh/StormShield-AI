# Notes on run 20261216-step4-fusion-smoke-b0f8

Added after the run, on the local copy. The run's own files are unchanged.

**A test of the scoring stage, not a result.** The first 20 validation
keyframes of blob 05 and the training sample, 50 resamples, with the tables cut to the keyframes at hand once the ground truth is loaded, in addition to the freeze
(scripts at 5ce73f1). It completed in 12.2 minutes. The 4 merge checks hold on all 20 keyframes,
and the 60 point estimates compared with the devkit's differ from them by at most
2.22e-16. Its intervals rest on 6 scenes and 50 resamples and are not to be read.

The memory in use on the runtime, logged every 20 seconds
(`results/step4_checks/memory_during_scoring.txt`, 37 lines within this run),
reached 9.2 GB of 13.0 GB.

The radar detector's validation boxes had already been split per blob by run
20261216-step4-fusion-smoke-df4a in the work folder of the runtime, and this
run reused those files. That is why the five `RD_seed*_val.json.gz` files of
run 20261214-step4-radar-train-f969 are not in this manifest's list of inputs,
although the boxes merged here come from them.

The scoring of all validation keyframes, run 20261216-step4-fusion-scored-4175, was started from this state of the scripts.
