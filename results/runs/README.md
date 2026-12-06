# Recorded runs

Every run made in Google Colab is recorded here, so that any number in a report
can be traced to the run that produced it.

- **One folder per run**, named `<date>-step<N>-<slug>-<id>`. It holds
  `manifest.json` (the notebook, the commit of the scripts, the machine and GPU
  model, library versions, inputs and checkpoints with their SHA-256, the
  nuScenes blobs, the seeds, every setting, and the outputs with their
  checksums), `log.txt` (the full log), `summary/` (the tables) and `raw/`
  (detections, per-box match tables, bootstrap replicates).
- **Saved twice.** The folder is written to Google Drive while the run is in
  progress, so a disconnected session loses nothing, and then copied here.
- **`raw/` is not in git.** It is large and can be regenerated from the inputs
  named in the manifest; it is kept on Drive and on the local disk.
- **One row per run** in [`RUN_LOG.csv`](../../RUN_LOG.csv) at the repository
  root: identifier, date, step, the question it serves, inputs, where the
  outputs are, status.

The folder and the log row are written by `scripts/run_registry.py`. Download
links for licensed data never appear in a manifest; inputs are recorded by
name, size and checksum.
