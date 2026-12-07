"""The confirmation run: one untouched blob, processed once, with nothing fitted.

docs/HYPOTHESES.md declares H1 before this runs: radar velocity lowers the velocity error of
LiDAR + camera beyond 30 m. Given the two detectors' outputs on the blob's keyframes, this
script, as one recorded run (run_registry.py):
  1. fuses them with the blend weight fixed in advance (fuse_fixed.py);
  2. scores every configuration with the official devkit on the blob's split (evaluate.py);
  3. repeats the devkit's matching and bootstraps over scenes (bootstrap_ci.py, confirmation
     mode), with the number of resamples and the seed rule of the estimation run, and checks
     its point estimates against step 2;
  4. writes the verdict: H1 is confirmed if the 95 % interval of the difference
     (L+C+Rv minus L+C, mean velocity error over the classes present, beyond 30 m) lies below zero.

Usage (the notebook colab/confirm_blob07.ipynb calls exactly this):
  python scripts/confirm_run.py --run-root RUNS --dataroot DATA --lidar centerpoint_train_blob07.json \
      --camera fcos3d_train_blob07.json --work /content/work_confirm --blob 7 --split train --blend-a 0.1
"""
import argparse
import csv
import gzip
import json
import os
import shutil
import subprocess
import sys

os.environ["MPLBACKEND"] = "Agg"   # no display here; Colab's inline backend is unknown to this environment

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from run_registry import Run, sha256  # noqa: E402
import bootstrap_ci  # noqa: E402


def stream(run, args):
    run.log("$ " + " ".join(args))
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        line = line.rstrip().rsplit(chr(13), 1)[-1]
        if line.strip() and "%|" not in line:
            run.log("  " + line)
    if proc.wait() != 0:
        raise RuntimeError(f"command failed with exit code {proc.returncode}: {' '.join(args)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--notebook", default="colab/confirm_blob07.ipynb")
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--lidar", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--blob", type=int, default=7)
    ap.add_argument("--split", default="train")
    ap.add_argument("--blend-a", type=float, default=0.1)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--checkpoint-addresses", default="{}")
    args = ap.parse_args()

    name = f"blob{args.blob:02d}"
    folder = f"fused_{name}"
    settings = dict(B=args.B, resampling_unit="scene", interval="95 % percentile", blend_weight=args.blend_a, fitted="nothing",
                    split=args.split, eval_config="detection_cvpr_2019", merge="lidar-primary", workers=args.workers,
                    range_slices=[bootstrap_ci.slice_tag(*s) for s in bootstrap_ci.DEFAULT_SLICES],
                    hypothesis=dict(id="H1", population=name, range="min30_max0", comparison="L+C+Rv minus L+C",
                                    metric="mAVE_present", rule="confirmed if the 95 % interval lies below zero",
                                    declared_in="docs/HYPOTHESES.md"))
    run = Run(args.run_root, step=1, slug=f"confirm-{name}", gap="Gap 3",
              description=f"Confirmation of H1 on {name} ({args.split} split), processed once: fixed blend weight {args.blend_a}, "
                          "nothing fitted; devkit evaluation and scene bootstrap of the far-range velocity error.",
              notebook=args.notebook, repo_dir=REPO, settings=settings, seeds={"bootstrap": args.seed},
              blobs=[args.blob], run_id=args.run_id)
    try:
        run.add_input(os.path.basename(REPO) + "/docs/HYPOTHESES.md", os.path.join(REPO, "docs", "HYPOTHESES.md"),
                      note="the declaration this run tests; its commit is in the scripts' git state")
        addresses = json.loads(args.checkpoint_addresses)
        for ck in args.checkpoints:
            run.add_checkpoint(os.path.basename(ck), ck, addresses.get(os.path.basename(ck)))
        det_dir = os.path.join(run.raw, "detections")
        os.makedirs(det_dir, exist_ok=True)
        for path in (args.lidar, args.camera):
            run.add_input(os.path.basename(path), path, note="detector output on the blob's keyframes, made in this session")
            gz = os.path.join(det_dir, os.path.basename(path) + ".gz")
            if not os.path.exists(gz):
                with open(path, "rb") as fi, gzip.open(gz + ".tmp", "wb", compresslevel=6) as fo:
                    shutil.copyfileobj(fi, fo, 1 << 22)
                os.replace(gz + ".tmp", gz)

        results = os.path.join(args.work, "results")
        fused = os.path.join(results, folder)
        if not os.path.exists(os.path.join(fused, "L+C+Rv.json")):
            stream(run, [sys.executable, os.path.join(HERE, "fuse_fixed.py"), "--dataroot", args.dataroot, "--lidar", args.lidar,
                         "--camera", args.camera, "--out", fused, "--split", args.split, "--blend-a", str(args.blend_a)])
        run.set("fused_files", {n: dict(bytes=os.path.getsize(os.path.join(fused, n)), sha256=sha256(os.path.join(fused, n)))
                                for n in sorted(os.listdir(fused)) if n.endswith(".json")})

        devkit = os.path.join(run.raw, "devkit")
        for mn in (0, 30):
            if not os.path.exists(os.path.join(devkit, f"eval_{name}", f"summary_min{mn}_max0_all.json")):
                stream(run, [sys.executable, os.path.join(HERE, "evaluate.py"), "--dataroot", args.dataroot, "--results", fused,
                             "--out", os.path.join(devkit, f"eval_{name}"), "--min-range", str(mn), "--eval-set", args.split,
                             "--gt-scenes-from-results"])

        match_dir = os.path.join(run.raw, "matches")
        ram = run.manifest["environment"].get("ram_gb") or 12
        stream(run, [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "match", "--dataroot", args.dataroot,
                     "--results-root", results, "--out", match_dir, "--only", folder, "--eval-set", args.split,
                     "--gt-scenes-from-results", "--workers", str(max(1, min(args.workers, int(ram // 8))))])
        stream(run, [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "boot", "--matches", match_dir, "--out", run.dir,
                     "--pilot", devkit, "--B", str(args.B), "--seed", str(args.seed), "--workers", str(args.workers),
                     "--confirm-folder", folder, "--confirm-name", name])

        check = os.path.join(run.summary, "check_against_devkit.csv")
        rows = list(csv.DictReader(open(check, newline=""))) if os.path.exists(check) else []
        if not rows:
            raise RuntimeError("the point estimates were not checked against the devkit evaluation")
        run.set("check_against_devkit", dict(values=len(rows), largest_abs_diff=max(float(r["abs_diff"]) for r in rows),
                                             frame_counts_equal=all(r["frames_devkit"] == r["frames_this_run"] for r in rows)))
        prim = list(csv.DictReader(open(os.path.join(run.summary, "primary_hypotheses.csv"), newline="")))
        if len(prim) != 1:
            raise RuntimeError(f"expected one primary hypothesis, found {len(prim)}")
        h = prim[0]
        confirmed = float(h["ci_high"]) < 0
        run.set("confirmation", dict(hypothesis="H1", confirmed=confirmed, scenes=int(h["scenes"]), frames=int(h["frames"]),
                                     without_radar=float(h["base"]), with_radar=float(h["with_change"]), diff=float(h["diff"]),
                                     ci_low=float(h["ci_low"]), ci_high=float(h["ci_high"]), rel_percent=float(h["rel_percent"]),
                                     p=float(h["p"])))
        run.log(f"H1 on {name}: velocity error beyond 30 m {float(h['base']):.4f} -> {float(h['with_change']):.4f} m/s, "
                f"difference {float(h['diff']):+.4f} [{float(h['ci_low']):+.4f}, {float(h['ci_high']):+.4f}], "
                f"{int(h['scenes'])} scenes, {int(h['frames'])} keyframes: {'CONFIRMED' if confirmed else 'NOT CONFIRMED'}")
        run.finish(outputs_drive=run.dir, notes=f"H1 {'confirmed' if confirmed else 'not confirmed'} on {name}")
    except Exception as exc:
        import traceback
        run.log("FAILED: " + traceback.format_exc())
        run.finish(status="failed", notes=str(exc)[:300], outputs_drive=run.dir)
        raise


if __name__ == "__main__":
    main()
