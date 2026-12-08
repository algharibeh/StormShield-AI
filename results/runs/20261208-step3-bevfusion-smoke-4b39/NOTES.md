# Notes on run 20261208-step3-bevfusion-smoke-4b39

Added after the run, on the local copy. The run's own files are unchanged.

**Failed after 0.2 minutes, at its first job.** BEVFusion's two compiled
operations did not build: the runtime's default toolkit was CUDA 13.0 with
GCC 13, PyTorch 2.1.2 was built with CUDA 12.1, and PyTorch's extension builder
refuses a compiler of another major CUDA version. No detector ran and the run
has no result.

The scripts were changed after this run (commit f9f5c87): the run looks for a
CUDA 12 compiler, installs one beside the default toolkit if absent, takes the
headers of the CUDA libraries from PyTorch's own wheels, and uses g++-11 as the
host compiler, because nvcc with GCC 13 fails on a header of PyTorch 2.1.
Run 20261208-step3-bevfusion-smoke-17a0 is the first with that build.
