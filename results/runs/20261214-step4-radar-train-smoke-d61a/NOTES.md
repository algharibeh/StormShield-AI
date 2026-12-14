# Notes on run 20261214-step4-radar-train-smoke-d61a

Added after the run, on the local copy. The run's own files are unchanged.

**Failed after 0.7 minutes, before the first training step.** The two radar
transforms were not registered in the training process: the configuration
named the module that defines them only after the framework had read its list
of imports. No model was trained.

The scripts were changed after this run (commit 8b14485): the module is
imported before the runner is built.
