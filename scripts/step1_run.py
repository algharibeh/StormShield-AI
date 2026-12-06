"""Step 1 as one recorded run: intervals and paired tests on the existing detection files.

Unpacks the fused result archives and the nuScenes metadata, opens a run folder
(run_registry.py), runs the two stages of bootstrap_ci.py with their output in the run's
log, and closes the run. No detector is run. An interrupted run is resumed by passing its
--run-id: finished match tables and finished bootstrap populations are kept.

Usage (Colab; the notebook colab/step1_bootstrap.ipynb calls exactly this):
  python scripts/step1_run.py --run-root /content/drive/MyDrive/StormShield-AI/runs \
      --inputs /content/drive/MyDrive/StormShield-AI/inputs/step1 --work /content/work \
      --B 5000 --seed 20261206 --workers 8
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tarfile

os.environ["MPLBACKEND"] = "Agg"   # no display here; Colab's inline backend is unknown to this environment

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from run_registry import Run, sha256  # noqa: E402
import bootstrap_ci  # noqa: E402


def stream(run, args, cwd=None):
    run.log("$ " + " ".join(args))
    proc = subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        line = line.rstrip().rsplit(chr(13), 1)[-1]      # keep the last state of a progress bar, not every redraw
        if line.strip() and "%|" not in line:
            run.log("  " + line)
    if proc.wait() != 0:
        raise RuntimeError(f"command failed with exit code {proc.returncode}: {' '.join(args)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True, help="where run folders are written (Google Drive in Colab)")
    ap.add_argument("--run-id", default=None, help="resume this run instead of opening a new one")
    ap.add_argument("--inputs", required=True, help="folder with the fused*.tar.xz archives and v1.0-trainval_meta.tgz")
    ap.add_argument("--work", required=True, help="local scratch folder for the unpacked inputs")
    ap.add_argument("--notebook", default="colab/step1_bootstrap.ipynb")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--only-folders", nargs="*", help="test: restrict the matching to these fused folders")
    ap.add_argument("--only-populations", nargs="*", help="test: restrict the bootstrap to these populations")
    args = ap.parse_args()

    settings = dict(B=args.B, resampling_unit="scene", interval="95 % percentile", test="two-sided paired bootstrap, centred",
                    primary_adjustment="Holm", exploratory_adjustment="Benjamini-Hochberg",
                    min_gt_present=bootstrap_ci.MIN_GT_PRESENT, few_scenes_flag=bootstrap_ci.FEW_SCENES,
                    range_slices=[bootstrap_ci.slice_tag(*s) for s in bootstrap_ci.DEFAULT_SLICES],
                    extra_slices={k: [bootstrap_ci.slice_tag(*s) for s in v] for k, v in bootstrap_ci.EXTRA_SLICES.items()},
                    primary_hypotheses=[dict(id=h[0], population=h[1], range=bootstrap_ci.slice_tag(*h[2]),
                                             comparison=f"{h[3][0]} minus {h[3][1]}", metric=h[4]) for h in bootstrap_ci.PRIMARY],
                    workers=args.workers, only_folders=args.only_folders, only_populations=args.only_populations,
                    eval_config="detection_cvpr_2019", eval_set="val")
    run = Run(args.run_root, step=1, slug="bootstrap", gap="Gap 3; Gap 4",
              description="Scene-level paired bootstrap of the nuScenes detection metrics on the existing fused result files: "
                          "95 % intervals per system, paired differences with p-values. Estimation; no detector is run.",
              notebook=args.notebook, repo_dir=REPO, settings=settings, seeds={"bootstrap": args.seed},
              blobs=bootstrap_ci.POOLED_BLOBS, run_id=args.run_id)
    try:
        results = os.path.join(args.work, "results")
        dataroot = os.path.join(args.work, "nuscenes")
        os.makedirs(results, exist_ok=True)
        os.makedirs(dataroot, exist_ok=True)
        archives = sorted(glob.glob(os.path.join(args.inputs, "fused*.tar.xz")))
        if not archives:
            raise RuntimeError(f"no fused*.tar.xz archive in {args.inputs}")
        for path in archives:
            name = os.path.basename(path)
            run.add_input(name, path)
            marker = os.path.join(results, "." + name + ".done")
            if not os.path.exists(marker):
                run.log(f"unpacking {name}")
                with tarfile.open(path, "r:xz") as tf:
                    tf.extractall(results)
                open(marker, "w").close()
        meta = os.path.join(args.inputs, "v1.0-trainval_meta.tgz")
        if not os.path.isdir(os.path.join(dataroot, "v1.0-trainval")):
            if not os.path.exists(meta):
                raise RuntimeError("v1.0-trainval_meta.tgz is not in the inputs folder and the metadata is not unpacked")
            run.log("unpacking v1.0-trainval_meta.tgz")
            with tarfile.open(meta, "r:gz") as tf:
                tf.extractall(dataroot)
        if os.path.exists(meta):
            run.add_input("v1.0-trainval_meta.tgz", meta, note="nuScenes v1.0 trainval metadata (annotations, poses, scene descriptions)")

        match_dir = os.path.join(run.raw, "matches")
        ram = run.manifest["environment"].get("ram_gb") or 12
        match_workers = max(1, min(args.workers, int(ram // 8)))    # the loaded dataset takes about 7 GB and each extra worker copies part of it
        cmd = [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "match", "--dataroot", dataroot,
               "--results-root", results, "--out", match_dir, "--workers", str(match_workers)]
        if args.only_folders:
            cmd += ["--only"] + args.only_folders
        stream(run, cmd)
        cmd = [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "boot", "--matches", match_dir, "--out", run.dir,
               "--pilot", os.path.join(REPO, "results"), "--B", str(args.B), "--seed", str(args.seed),
               "--workers", str(args.workers)]
        if args.only_populations:
            cmd += ["--only"] + args.only_populations
        stream(run, cmd)

        sources = {}
        for path in sorted(glob.glob(os.path.join(match_dir, "*.npz"))):
            import numpy as np
            m = json.loads(str(np.load(path)["meta"]))
            sources[f"{m['folder']}/{m['config']}.json"] = dict(sha256=m["source_sha256"], bytes=m["source_bytes"], frames=m["frames"])
        run.set("result_files", sources)
        check = os.path.join(run.summary, "check_against_devkit.csv")
        if os.path.exists(check):
            rows = list(csv.DictReader(open(check, newline="")))
            run.set("check_against_devkit", dict(values=len(rows), largest_abs_diff=max(float(r["abs_diff"]) for r in rows),
                                                 frame_counts_equal=all(r["frames_devkit"] == r["frames_this_run"] for r in rows)))
        run.finish(outputs_drive=run.dir)
    except Exception as exc:
        run.log(f"FAILED: {exc}")
        run.finish(status="failed", notes=str(exc), outputs_drive=run.dir)
        raise


if __name__ == "__main__":
    main()
