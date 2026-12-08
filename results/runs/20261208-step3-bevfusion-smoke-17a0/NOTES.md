# Notes on run 20261208-step3-bevfusion-smoke-17a0

Added after the run, on the local copy. The run's own files are unchanged.

**Every BEVFusion number of this run is invalid. Superseded by run
20261208-step3-bevfusion-smoke-4cd4.**

What is valid:

- **The build.** This run built BEVFusion's two compiled operations itself
  (`bevfusion_operations` in the manifest: CUDA 12.5 compiler, g++ 11.5, the two
  libraries with their checksums). The manifest lists no installed package
  because `cuda-nvcc-12-5`, `cuda-cudart-dev-12-5` and `g++-11` had been
  installed by hand in the same runtime a few minutes earlier, while the fix
  was being tried. Later runs on that runtime reuse these two libraries.
- **The input audit** (`summary/condition_audit.csv`). It runs the data
  pipelines only. On the first 20 keyframes: black images have a largest pixel
  value of 0; the empty cloud has 0 points; a single sweep leaves 22.5 % of the
  points of the ten-sweep cloud; the exact thinning leaves 25.0 %; the thinning
  of the earlier measurement, `PointSample(num_points=0.25)`, leaves between
  27 % and 92 % (mean 57 %).
- **The late-fusion rows**, which are read from existing files.

What is not valid:

- **BEVFusion's detections.** With all sensors the camera + LiDAR model scored
  mAP 0.018 and the LiDAR-only model 0.000 on 120 keyframes. The public
  checkpoints store their sparse-convolution weights in the layout of spconv 2,
  (out, D, H, W, in). spconv was not installed, MMDetection3D fell back to
  MMCV's sparse convolution, whose layout is (D, H, W, in, out), and the weights
  were loaded in the wrong orientation. Every table row that involves BF, BFz
  or BFL is therefore noise, and so are the two latency rows as a description
  of a working model.

The scripts were changed after this run (commit 583d6cf): the notebook installs
spconv, the run refuses to start without it and records its version, and it
stops after the devkit scoring if the LiDAR-only BEVFusion scores below the
pillar CenterPoint on the same keyframes.
