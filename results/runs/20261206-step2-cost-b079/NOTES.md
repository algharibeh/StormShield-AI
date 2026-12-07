# Notes on run 20261206-step2-cost-b079

Added after the run, on the local copy. The run's own files are unchanged.

**Superseded by run 20261207-step2-cost-fb0a**, made on the same runtime with
the two faults below fixed. Use that run's tables.

1. **Two self-checks in the manifest read `false` and are wrong.** The script
   compared a per-image index of the camera dataset with a per-keyframe index
   of the LiDAR dataset. A diagnostic run in the same runtime printed the first
   three camera batches: each holds CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT,
   CAM_BACK, CAM_BACK_LEFT and CAM_BACK_RIGHT of one keyframe (image indices
   0 to 5, 6 to 11, 12 to 17; 5,484 images = 914 keyframes x 6). The detector
   latencies of this run are therefore per keyframe, as labelled.
2. **The two "data pipeline" rows of `latency_components.csv` do not measure
   the data pipeline.** They are the wait for the next batch while two loader
   workers read ahead during the model step (3.4 ms and 12.1 ms medians). They
   must not be quoted as the cost of reading and transforming the inputs.

The detector, pair, fusion-step, memory and parameter figures are not affected
by either fault.
