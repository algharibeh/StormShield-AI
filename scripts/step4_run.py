"""Step 4 in Colab (docs/STEP4_PLAN.md). Each command is one recorded run.

  data    fetch the radar files of the blobs, write the radar input of every keyframe, the info files
          and the checks of the input. The radar inputs are stored in the run folder, one archive per
          blob, so that another runtime can take them from there instead of fetching the blobs again.
  train   train the radar-only detector for the listed seeds and run each on the validation keyframes
          and on a sample of training scenes. --mode time trains one epoch, to fix the budget;
          --frames N is a test on a few keyframes.
  score   merge the three sets of boxes under both rules and every failure case, match them against
          the ground truth blob by blob, resample scenes, and write the tables.

Usage (see colab/step4_radar_detector.ipynb):
  python scripts/step4_run.py data  --run-root RUNS --dataroot DATA --links LINKS.json --bins BINS --blobs 1 2 ... 10
  python scripts/step4_run.py train --run-root RUNS --data-run RUNS/<data run> --bins BINS --mmdet3d MM --seeds 0 1 2 3 4
  python scripts/step4_run.py score --run-root RUNS --dataroot DATA --inputs INPUTS --train-run RUNS/<train run> --seeds 0 1 2 3 4
"""
import argparse
import concurrent.futures
import csv
import gc
import glob
import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from run_registry import Run  # noqa: E402

VAL_BLOBS = [1, 2, 3, 4, 5, 6, 8, 9, 10]
GAP = "Gap 1; D2"
PLAN = "docs/STEP4_PLAN.md"
SLICES = [[0, 0], [30, 0]]
CASES = {"clean": "all sensors", "sw1": "LiDAR on a single sweep", "thin25": "LiDAR thinned to exactly 25 % of the points"}
RULES = {"P": "priority", "W": "wbf"}
# a set of result files with more keyframes than this is matched by one process: two workers each hold a blob's boxes beside the
# tables, and on a runtime with 12.7 GB of memory that left too little room for the largest blobs
ONE_WORKER_ABOVE = 1000


def stream(run, args, cwd=None, env=None, keep=None):
    run.log("$ " + " ".join(args))
    proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            encoding="utf-8", errors="replace")
    tail = []
    for line in proc.stdout:
        line = line.rstrip().rsplit(chr(13), 1)[-1]
        if line.strip() and "%|" not in line and "elapsed:" not in line:
            tail = (tail + [line])[-40:]
            if keep is None or keep(line):
                run.log("  " + line)
    if proc.wait() != 0:
        if keep is not None:
            for line in tail:
                run.log("  | " + line)
        raise RuntimeError(f"command failed with exit code {proc.returncode}: {' '.join(args)}")


def in_child(fn):
    """Run fn in a forked child process and wait for it.

    What fn allocates goes back to the system when the child ends. Done in this process, the merges of a blob left
    their memory beside the tables that the matching loads next, and the two together passed the memory of the
    runtime on the largest blob. Where there is no fork, fn runs in this process."""
    if not hasattr(os, "fork"):
        return fn()
    sys.stdout.flush()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            fn()
            code = 0
        except BaseException:
            import traceback
            traceback.print_exc(file=sys.stdout)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    if os.waitpid(pid, 0)[1] != 0:
        raise RuntimeError("the merges of this blob failed in their child process; see the lines above")


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".part", path)


def tag_of(blob):
    return f"blob{blob:02d}"


def fetch(dataroot, url, patterns):
    """Download an archive and extract the members that match, as it arrives. The address travels in the
    environment and is never written to the log. Returns (ok, last lines of output without the address)."""
    cmd = 'set -o pipefail; wget -qO- "$NUSC_URL" | tar -xzf - ' + ("--wildcards " + " ".join(f"'{p}'" for p in patterns) if patterns else "")
    out = ""
    for _ in (1, 2, 3):
        proc = subprocess.run(cmd, shell=True, executable="/bin/bash", cwd=dataroot, env=dict(os.environ, NUSC_URL=url),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode == 0:
            return True, ""
        out = (proc.stdout or "").replace(url, "<address>").strip()[-200:]
    return False, out


def docs_as_inputs(run):
    run.add_input(os.path.basename(REPO) + "/" + PLAN, os.path.join(REPO, PLAN),
                  note="what is trained, the merge rules, the comparisons, the expectations and the verdict rules, committed before any training")


# --------------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------------
def cmd_data(args):
    blobs = [int(b) for b in args.blobs]
    run = Run(args.run_root, step=4, slug=args.slug, gap=GAP,
              description="Step 4, the radar input: the radar files of the listed blobs are fetched, the returns of each keyframe and "
                          "of the sweeps before it are moved into the keyframe's LiDAR frame and stored, the info files of the "
                          "training and validation keyframes are written from the nuScenes tables, and the input is checked.",
              notebook=args.notebook, repo_dir=REPO, blobs=blobs, run_id=args.run_id,
              settings=dict(sweeps=args.sweeps, columns="x y z rcs vx vy age flag", returns="all; the default filters are a flag",
                            frame="LiDAR frame of the keyframe", limit_per_blob=args.limit or "none", plan=PLAN))
    try:
        docs_as_inputs(run)
        links = json.load(open(args.links))
        os.makedirs(args.dataroot, exist_ok=True)
        os.makedirs(args.bins, exist_ok=True)
        if not os.path.isdir(os.path.join(args.dataroot, "v1.0-trainval")):
            t0 = time.time()
            ok, out = fetch(args.dataroot, links["meta"], [])
            if not ok:
                raise RuntimeError("metadata: the archive could not be fetched: " + out)
            run.log(f"metadata fetched in {time.time() - t0:.0f} s")
        store = os.path.join(run.raw, "radar_input")
        per_blob = os.path.join(run.raw, "keyframes")
        for d in (store, per_blob):
            os.makedirs(d, exist_ok=True)
        arch = lambda b: os.path.join(store, tag_of(b) + ".tar.gz")
        have = lambda b: os.path.exists(arch(b)) and os.path.exists(os.path.join(per_blob, tag_of(b) + ".json"))

        def restore(b):
            marker = os.path.join(args.bins, f".{tag_of(b)}.done")
            if not os.path.exists(marker):
                with tarfile.open(arch(b), "r:gz") as tf:
                    tf.extractall(args.bins)
                open(marker, "w").close()
                run.log(f"{tag_of(b)}: radar inputs taken from the run folder")

        for b in [b for b in blobs if have(b)]:
            restore(b)
        todo = [b for b in blobs if not have(b)]
        for i in range(0, len(todo), args.parallel):
            chunk = todo[i:i + args.parallel]
            t0 = time.time()

            def get(b):
                marker = os.path.join(args.dataroot, f".{tag_of(b)}.radar")
                if os.path.exists(marker):
                    return b, True, ""
                ok, out = fetch(args.dataroot, links[tag_of(b)], ["samples/RADAR_*", "sweeps/RADAR_*"])
                if ok:
                    open(marker, "w").close()
                return b, ok, out

            with concurrent.futures.ThreadPoolExecutor(len(chunk)) as ex:
                for b, ok, out in ex.map(get, chunk):
                    if not ok:
                        raise RuntimeError(f"{tag_of(b)}: the archive could not be fetched: {out}")
            run.log(f"radar files of {', '.join(tag_of(b) for b in chunk)} fetched in {(time.time() - t0) / 60:.1f} min; "
                    f"{shutil.disk_usage(args.dataroot).free / 1e9:.0f} GB free")
            for b in chunk:
                t0 = time.time()
                table = os.path.join(per_blob, tag_of(b) + ".csv")
                cmd = [sys.executable, os.path.join(HERE, "step4_radar_data.py"), "bins", "--dataroot", args.dataroot, "--out", args.bins,
                       "--sweeps", str(args.sweeps), "--blob", str(b), "--table", table, "--summary", os.path.join(per_blob, tag_of(b) + ".part.json"),
                       "--workers", str(args.workers)] + (["--limit", str(args.limit)] if args.limit else [])
                stream(run, cmd)
                names = [r["file"] for r in csv.DictReader(open(table, newline=""))]
                with tarfile.open(arch(b) + ".part", "w:gz", compresslevel=1) as tf:
                    for n in names:
                        tf.add(os.path.join(args.bins, n), arcname=n)
                os.replace(arch(b) + ".part", arch(b))
                os.replace(os.path.join(per_blob, tag_of(b) + ".part.json"), os.path.join(per_blob, tag_of(b) + ".json"))
                open(os.path.join(args.bins, f".{tag_of(b)}.done"), "w").close()
                run.log(f"{tag_of(b)}: {len(names)} keyframes written and archived in {(time.time() - t0) / 60:.1f} min, "
                        f"{os.path.getsize(arch(b)) / 1e6:.0f} MB")
        rows = []
        for b in blobs:
            rows += [dict(blob=b, **r) for r in csv.DictReader(open(os.path.join(per_blob, tag_of(b) + ".csv"), newline=""))]
        write_csv(os.path.join(run.summary, "radar_keyframes.csv"), rows)
        write_csv(os.path.join(run.summary, "radar_input_by_blob.csv"), [json.load(open(os.path.join(per_blob, tag_of(b) + ".json"))) for b in blobs])
        check = os.path.join(run.summary, "radar_check.json")
        if not os.path.exists(check):
            stream(run, [sys.executable, os.path.join(HERE, "step4_radar_data.py"), "check", "--dataroot", args.dataroot, "--sweeps", str(args.sweeps),
                         "--keyframes", str(args.check_keyframes), "--out", check])
        env = dict(os.environ, PYTHONPATH=f"{args.mmdet3d}{os.pathsep}{HERE}")
        stream(run, [sys.executable, os.path.join(HERE, "step4_detector.py"), "unit", "--out", os.path.join(run.summary, "augmentation_test.json")], env=env)
        infos = os.path.join(run.raw, "infos")
        stream(run, [sys.executable, os.path.join(HERE, "step4_detector.py"), "infos", "--dataroot", args.dataroot, "--bins", args.bins, "--out", infos], env=env)
        shutil.copyfile(os.path.join(infos, "infos_summary.json"), os.path.join(run.summary, "infos_summary.json"))
        s = json.load(open(os.path.join(infos, "infos_summary.json")))
        run.set("keyframes", s["keyframes"])
        run.finish(outputs_drive=run.dir, notes=f"radar input of {len(rows)} keyframes of blobs {' '.join(map(str, blobs))}; "
                                                f"info files: {s['keyframes']}")
    except Exception as exc:
        run.finish(status="failed", notes=str(exc)[:300], outputs_drive=run.dir)
        raise


# --------------------------------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------------------------------
def gz_copy(src, dst):
    with open(src, "rb") as fi, gzip.open(dst + ".part", "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo, 1 << 22)
    os.replace(dst + ".part", dst)


def cmd_train(args):
    seeds = [int(s) for s in args.seeds]
    timing = args.mode == "time"
    if timing:
        seeds = seeds[:1]                                # the timing epoch is trained once
    epochs = 1 if timing else args.epochs
    run = Run(args.run_root, step=4, slug=args.slug, gap=GAP,
              description=("Step 4, timing: one epoch of the radar-only detector on the training split, to fix the budget before the seeds start."
                           if timing else
                           "Step 4, the radar-only detector: CenterPoint with pillars at radar scale, trained from random initialisation on "
                           "the training split for each seed, then run once on the validation keyframes and on a sample of training scenes."),
              notebook=args.notebook, repo_dir=REPO, seeds={"training": seeds}, run_id=args.run_id,
              settings=dict(mode=args.mode, epochs=epochs, batch=args.batch, half_width=bool(args.half_width), frames=args.frames or "all",
                            half_precision="network in half precision, loss in single precision" if not args.no_amp else "none",
                            heatmap_bias="-2.19, set before the first iteration (the framework's initialisation does not reach it)",
                            score_threshold=0.01, pillar_m=0.8, grid="128 x 128", features=8, targets="annotated boxes with at least one radar return",
                            weights="after the last epoch; no selection on validation data", data_run=os.path.basename(os.path.normpath(args.data_run)), plan=PLAN))
    try:
        docs_as_inputs(run)
        infos = os.path.join(args.data_run, "raw", "infos")
        for n in ("radar_infos_train.pkl", "radar_infos_val.pkl", "radar_infos_trainsub.pkl", "class_means.json"):
            run.add_input(os.path.basename(os.path.normpath(args.data_run)) + "/raw/infos/" + n, os.path.join(infos, n), note="written by the data run")
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        run.log(f"GPU: {gpu or 'none'}; seeds {seeds}; {epochs} epochs; batch {args.batch}")
        env = dict(os.environ, PYTHONPATH=f"{args.mmdet3d}{os.pathsep}{HERE}", MPLBACKEND="Agg")
        wdir, ddir = os.path.join(run.raw, "weights"), os.path.join(run.raw, "detections")
        for d in (wdir, ddir):
            os.makedirs(d, exist_ok=True)
        common = ["--bins", args.bins, "--infos", infos, "--batch", str(args.batch), "--workers", str(args.workers)]
        common += (["--half-width"] if args.half_width else []) + (["--frames", str(args.frames)] if args.frames else [])
        common += ["--no-amp"] if args.no_amp else []
        quiet = lambda l: ("STEP4_" in l or "Epoch(train)" in l and "][" in l and l.split("][")[1].split("/")[0].strip().endswith(("500", "000"))
                           or "Traceback" in l or "Error" in l or "Saving checkpoint" in l)
        for s in seeds:
            weights = os.path.join(wdir, f"rd_seed{s}.pth")
            work = os.path.join(args.work, run.run_id, f"seed{s}")      # training resumes only inside the same run
            if not os.path.exists(weights):
                stream(run, [sys.executable, os.path.join(HERE, "step4_detector.py"), "train", "--seed", str(s), "--epochs", str(epochs),
                             "--work-dir", work, "--out", weights] + common, cwd=args.mmdet3d, env=env, keep=quiet)
                shutil.copyfile(os.path.join(work, "config_used.py"), os.path.join(wdir, f"rd_seed{s}.config.py"))
            for split in (["trainsub"] if timing or args.skip_val else ["val", "trainsub"]):
                gz = os.path.join(ddir, f"RD_seed{s}_{split}.json.gz")
                if os.path.exists(gz):
                    continue
                import pickle
                if not pickle.load(open(os.path.join(infos, f"radar_infos_{split}.pkl"), "rb"))["data_list"]:
                    run.log(f"seed {s}: the {split} info file holds no keyframe; skipped")      # a test on part of the data
                    continue
                out = os.path.join(args.work, run.run_id, "det", f"RD_seed{s}_{split}.json")
                stream(run, [sys.executable, os.path.join(HERE, "step4_detector.py"), "infer", "--seed", str(s), "--ckpt", weights, "--split", split,
                             "--work-dir", os.path.join(work, "infer_" + split), "--out", out] + common, cwd=args.mmdet3d, env=env, keep=quiet)
                shutil.copyfile(os.path.splitext(out)[0] + ".info.json", os.path.join(ddir, f"RD_seed{s}_{split}.info.json"))
                gz_copy(out, gz)
                os.remove(out)
            # the learning check: the boxes on the sample of training scenes against their ground truth (no validation keyframe)
            lc = os.path.join(run.raw, "learning_check", f"seed{s}")
            gz = os.path.join(ddir, f"RD_seed{s}_trainsub.json.gz")
            if os.path.exists(gz) and not os.path.exists(os.path.join(lc, "summary_min0_max0_all.json")):
                tmp = os.path.join(args.work, run.run_id, "det", f"RD_seed{s}_trainsub.json")
                with gzip.open(gz, "rb") as fi, open(tmp, "wb") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 22)
                stream(run, [sys.executable, os.path.join(HERE, "evaluate.py"), "--dataroot", args.dataroot, "--results", tmp, "--eval-set", "train",
                             "--gt-scenes-from-results", "--out", lc], env=env, keep=lambda l: l.startswith(("RD_seed", "config ", "slice")))
                os.remove(tmp)
        tr = [json.load(open(os.path.join(wdir, f"rd_seed{s}.train.json"))) for s in seeds]
        lrows = []
        for s in seeds:
            p = os.path.join(run.raw, "learning_check", f"seed{s}", "summary_min0_max0_all.json")
            if os.path.exists(p):
                for name, r in json.load(open(p)).items():
                    lrows.append(dict(seed=s, file=name, population="sample of training scenes", **{k: v for k, v in r.items() if not isinstance(v, (dict, list))},
                                      **{"AP_" + c: v for c, v in (r.get("per_class_ap") or {}).items()}))
        if lrows:
            write_csv(os.path.join(run.summary, "learning_check.csv"), lrows)
        write_csv(os.path.join(run.summary, "training.csv"), tr)
        write_csv(os.path.join(run.summary, "detector_passes.csv"),
                  [dict(json.load(open(p)), file=os.path.basename(p).replace(".info.json", ".json.gz")) for p in sorted(glob.glob(os.path.join(ddir, "*.info.json")))])
        per_epoch = sum(t["seconds_per_epoch"] for t in tr) / len(tr)
        if timing:
            fit = int(5 * 3600 // per_epoch)
            json.dump(dict(seconds_per_epoch=per_epoch, hours_for_20_epochs=per_epoch * 20 / 3600, hours_for_12_epochs=per_epoch * 12 / 3600,
                           epochs_that_fit_in_five_hours=fit,
                           by_the_rule=("20 epochs, the design stands" if fit >= 20 else f"{fit} epochs" if fit >= 12 else "12 epochs do not fit: the backbone widths are halved and one epoch is timed again"),
                           half_precision=not args.no_amp,
                           budget_rule="20 epochs within five hours of one T4 per seed; otherwise fewer epochs, not below 12; then half widths",
                           gpu=tr[0]["gpu"], batch=args.batch, half_width=bool(args.half_width), iterations_per_epoch=tr[0]["iterations_per_epoch"]),
                      open(os.path.join(run.summary, "timing.json"), "w"), indent=1)
        run.finish(outputs_drive=run.dir, notes=(f"one epoch took {per_epoch / 60:.1f} min ({per_epoch * 20 / 3600:.2f} h for 20 epochs)" if timing else
                                                 f"{len(seeds)} seeds, {epochs} epochs each, {per_epoch / 60:.1f} min per epoch; loss "
                                                 + "; ".join(f"seed {t['seed']}: {t['loss_first']:.2f} to {t['loss_last']:.2f}" for t in tr)))
    except Exception as exc:
        run.finish(status="failed", notes=str(exc)[:300], outputs_drive=run.dir)
        raise


# --------------------------------------------------------------------------------------------------
# score
# --------------------------------------------------------------------------------------------------
def cfg_file(name):
    """System name -> name of its result file and match tables."""
    return name.replace("/", "-").replace(":", "").replace("@", "-")


def system_names(seeds):
    fixed = ["clean/C", "clean/L", "clean/P:L+C", "clean/W:L+C", "clean/P:C", "clean/C+Rv", "clean/L+Rv", "clean/L+C+Rv", "clean/BF", "nolidar/BF"]
    seeded = ["clean/RD", "clean/P:C+RD", "clean/W:C+RD", "clean/P:L+RD", "clean/W:L+RD", "clean/P:L+C+RD", "clean/W:L+C+RD"]
    for g in ("sw1", "thin25"):
        fixed += [f"{g}/L", f"{g}/P:L+C", f"{g}/W:L+C"]
        seeded += [f"{g}/P:L+C+RD", f"{g}/W:L+C+RD"]
    return fixed, seeded


def comparisons(seeded):
    """(a, b, group) by system base name; a seeded name stands for each seed in turn."""
    c = []
    for r in "PW":
        c += [(f"clean/{r}:C+RD", "clean/C", "adds"), (f"clean/{r}:L+RD", "clean/L", "adds"), (f"clean/{r}:L+C+RD", "clean/P:L+C", "adds"),
              (f"clean/{r}:C+RD", "clean/C+Rv", "detector-vs-cue"), (f"clean/{r}:L+RD", "clean/L+Rv", "detector-vs-cue"),
              (f"clean/{r}:L+C+RD", "clean/L+C+Rv", "detector-vs-cue"),
              (f"clean/{r}:L+C+RD", "clean/L", "part1"), (f"clean/{r}:L+C+RD", "clean/C", "part1"), (f"clean/{r}:L+C+RD", "clean/RD", "part1"),
              (f"clean/{r}:C+RD", "clean/C", "part2-lidar-removed"), (f"clean/{r}:C+RD", "clean/RD", "part2-lidar-removed"),
              (f"clean/{r}:L+RD", "clean/L", "part2-cameras-removed"), (f"clean/{r}:L+RD", "clean/RD", "part2-cameras-removed"),
              (f"clean/{r}:L+C", "clean/L", "part2-radar-removed"), (f"clean/{r}:L+C", "clean/C", "part2-radar-removed"),
              ("clean/BF", f"clean/{r}:L+C+RD", "feature-level"), ("nolidar/BF", f"clean/{r}:C+RD", "feature-level")]
        for g in ("sw1", "thin25"):
            c += [(f"{g}/{r}:L+C+RD", f"{g}/P:L+C", "degraded"), (f"{g}/{r}:L+C+RD", f"{g}/L", "degraded")]
    c += [("clean/P:C+RD", "clean/P:C", "adds"), ("clean/W:L+C+RD", "clean/W:L+C", "adds"), ("clean/P:C", "clean/C", "merge-alone"),
          ("clean/RD", "clean/C", "radar-alone"), ("clean/RD", "clean/L", "radar-alone")]
    for x in ("C+RD", "L+RD", "L+C+RD", "L+C"):
        c.append((f"clean/W:{x}", f"clean/P:{x}", "rules"))
    for g in ("sw1", "thin25"):
        c += [(f"{g}/W:L+C+RD", f"{g}/P:L+C+RD", "rules"), (f"{g}/W:L+C", f"{g}/P:L+C", "rules"), (f"{g}/W:L+C+RD", f"{g}/W:L+C", "degraded")]
    return c


def differences():
    """Difference of differences: what the radar detector adds under a degraded LiDAR minus what it adds with all sensors."""
    return [(f"{g}/{r}:L+C+RD", f"{g}/{b}", f"clean/{r}:L+C+RD", f"clean/{b}", "degraded-minus-clean")
            for g in ("sw1", "thin25") for r, b in (("P", "P:L+C"), ("W", "W:L+C"))]


def cmd_score(args):
    import numpy as np
    import step4_fuse as f4
    seeds = [int(s) for s in args.seeds]
    blobs = [int(b) for b in args.blobs]
    fixed, seeded = system_names(seeds)
    run = Run(args.run_root, step=4, slug=args.slug, gap=GAP,
              description="Step 4, the fusion of three sets of boxes: the radar detector's boxes of each seed are merged with the LiDAR and "
                          "camera detectors' boxes under the priority rule and under weighted boxes fusion, with all sensors, with a "
                          "sensor removed and with a degraded LiDAR; every file is matched against the ground truth blob by blob and the "
                          "scenes are resampled. Nothing is trained or fitted in this run.",
              notebook=args.notebook, repo_dir=REPO, seeds={"radar_detector": seeds, "bootstrap": args.seed}, blobs=blobs, run_id=args.run_id,
              settings=dict(rules=RULES, cases=CASES, radius_m=f4.RADIUS, same_sensor_m=f4.SAME_SENSOR, wbf_radius_m=f4.WBF_RADIUS,
                            max_boxes=f4.MAX_BOXES, B=args.B, slices=SLICES, frames=args.frames or "all",
                            train_run=os.path.basename(os.path.normpath(args.train_run)), plan=PLAN))
    try:
        docs_as_inputs(run)
        res_root, match_dir = os.path.join(args.work, "results"), os.path.join(run.raw, "matches")
        rd_dir = os.path.join(args.work, "rd")
        for d in (res_root, match_dir, rd_dir, os.path.join(run.raw, "merge")):
            os.makedirs(d, exist_ok=True)
        # ---- the keyframes: blob, scene and the vehicle's position, from the tables
        maps = os.path.join(args.work, "keyframes.json")
        if not os.path.exists(maps):
            from common import load_nusc
            from nuscenes.utils import splits
            nusc = load_nusc(args.dataroot, "v1.0-trainval")
            names = sorted(s["name"] for s in nusc.scene)
            val = set(splits.val)
            kf = {}
            for s in nusc.sample:
                sc = nusc.get("scene", s["scene_token"])["name"]
                pose = nusc.get("ego_pose", nusc.get("sample_data", s["data"]["LIDAR_TOP"])["ego_pose_token"])
                kf[s["token"]] = dict(blob=names.index(sc) // 85 + 1, val=sc in val, ego=pose["translation"][:2])
            json.dump(kf, open(maps, "w"))
            del nusc
            gc.collect()
        kf = json.load(open(maps))
        tokens = {b: sorted(t for t, v in kf.items() if v["val"] and v["blob"] == b) for b in blobs}
        if args.frames:
            tokens = {b: v[:args.frames] for b, v in tokens.items()}
        ego = {t: v["ego"] for t, v in kf.items()}
        # ---- the radar detector's boxes, one file per seed and blob
        det = os.path.join(args.train_run, "raw", "detections")
        for s in seeds:
            if all(os.path.exists(os.path.join(rd_dir, f"s{s}_{tag_of(b)}.json")) for b in blobs):
                continue
            src = os.path.join(det, f"RD_seed{s}_val.json.gz")
            run.add_input(os.path.basename(os.path.normpath(args.train_run)) + f"/raw/detections/RD_seed{s}_val.json.gz", src, note="boxes of the radar detector")
            res = json.load(gzip.open(src, "rt"))["results"]
            for b in blobs:
                missing = [t for t in tokens[b] if t not in res]
                if missing and not args.frames:
                    raise RuntimeError(f"seed {s}: {len(missing)} validation keyframes of {tag_of(b)} have no radar result")
                json.dump({t: res.get(t, []) for t in tokens[b]}, open(os.path.join(rd_dir, f"s{s}_{tag_of(b)}.json"), "w"))
            del res
            gc.collect()
        # ---- merge and match, one blob at a time
        counts_path = os.path.join(run.raw, "merge", "counts.json")
        counts = json.load(open(counts_path)) if os.path.exists(counts_path) else {}
        checks_path = os.path.join(run.raw, "merge", "checks.json")
        checks = json.load(open(checks_path)) if os.path.exists(checks_path) else {}
        for b in blobs:
            folder = f"fused_s4b{b:02d}"
            done = os.path.join(match_dir, f".{folder}.done")
            if os.path.exists(done):
                continue
            t0 = time.time()
            out_dir = os.path.join(res_root, folder)
            shutil.rmtree(out_dir, ignore_errors=True)
            os.makedirs(out_dir)
            pack = os.path.join(args.inputs, f"s4in_{tag_of(b)}.zip")
            run.add_input(os.path.basename(pack), pack, note="existing result files of the earlier measurements, cut to this blob's validation keyframes")
            toks = tokens[b]

            def merge():
                tokset = set(toks)
                with zipfile.ZipFile(pack) as z:
                    rd = lambda n: {t: v for t, v in json.loads(z.read(n))["results"].items() if t in tokset}
                    C, L, LC = rd("C.json"), rd("L.json"), rd("L+C.json")
                    extra = {"clean/C+Rv": rd("C+Rv.json"), "clean/L+Rv": rd("L+Rv.json"), "clean/L+C+Rv": rd("L+C+Rv.json"),
                             "clean/BF": rd("BF.json"), "nolidar/BF": rd("BF_lidargone.json")}
                    Lc = {"clean": L, "sw1": rd("L_sw1.json"), "thin25": rd("L_thin25.json")}

                def meta(name):
                    case, base = name.split("@")[0].split("/")
                    base = base.split(":")[-1]
                    if base == "BF":
                        return True, case != "nolidar", False
                    return "C" in base, "L" in base, "R" in base

                def put(name, results, detail=None):
                    uc, ul, ur = meta(name)
                    with open(os.path.join(out_dir, cfg_file(name) + ".json"), "w") as fh:
                        json.dump({"meta": dict(use_camera=bool(uc), use_lidar=bool(ul), use_radar=bool(ur), use_map=False, use_external=False),
                                   "results": {t: results.get(t, []) for t in toks}}, fh)
                    if detail is not None:
                        counts.setdefault(name, {})[tag_of(b)] = detail

                put("clean/C", C)
                for name, res in extra.items():
                    put(name, res)
                kept = {g: {t: f4.lidar_camera(Lg.get(t, []), C.get(t, [])) for t in toks} for g, Lg in Lc.items()}
                kept_c = {t: f4.lidar_camera([], C.get(t, [])) for t in toks}
                kept_l = {g: {t: f4.lidar_camera(Lg.get(t, []), []) for t in toks} for g, Lg in Lc.items()}
                same = lambda a, c: sorted((x["detection_name"], round(x["detection_score"], 9), tuple(round(v, 6) for v in x["translation"])) for x in a) == \
                    sorted((x["detection_name"], round(x["detection_score"], 9), tuple(round(v, 6) for v in x["translation"])) for x in c)
                clean = lambda boxes: [f4._clean(x) for x in boxes]
                chk = dict(keyframes=len(toks),
                           priority_without_radar_equals_existing_L_plus_C=sum(same(kept["clean"][t], LC.get(t, [])) for t in toks),
                           priority_with_lidar_only_equals_the_lidar_boxes=sum(same(kept_l["clean"][t], sorted(L.get(t, []), key=lambda x: -x["detection_score"])[:f4.MAX_BOXES]) for t in toks))
                for g in CASES:
                    put(f"{g}/L", Lc[g])
                    put(f"{g}/P:L+C", {t: clean(kept[g][t]) for t in toks})
                    r, d = f4.merge_files(toks, lidar=Lc[g], camera=C, rule="wbf")
                    put(f"{g}/W:L+C", r, d)
                put("clean/P:C", {t: clean(kept_c[t]) for t in toks})
                one, _ = f4.merge_files(toks, lidar=L, rule="wbf")
                chk["wbf_of_the_lidar_detector_alone_equals_its_boxes"] = sum(same(one[t], kept_l["clean"][t]) for t in toks)
                for s in seeds:
                    R = json.load(open(os.path.join(rd_dir, f"s{s}_{tag_of(b)}.json")))
                    sd = f"@s{s}"
                    put("clean/RD" + sd, R)
                    if s == seeds[0]:
                        one, _ = f4.merge_files(toks, radar=R, rule="wbf")
                        chk["wbf_of_the_radar_detector_alone_equals_its_boxes"] = sum(same(one[t], sorted(R[t], key=lambda x: -x["detection_score"])[:f4.MAX_BOXES]) for t in toks)
                    for name, kw, k in (("clean/P:C+RD", dict(camera=C), kept_c), ("clean/P:L+RD", dict(lidar=L), kept_l["clean"]),
                                        ("clean/P:L+C+RD", dict(lidar=L, camera=C), kept["clean"]),
                                        ("sw1/P:L+C+RD", dict(lidar=Lc["sw1"], camera=C), kept["sw1"]), ("thin25/P:L+C+RD", dict(lidar=Lc["thin25"], camera=C), kept["thin25"])):
                        r, d = f4.merge_files(toks, radar=R, ego=ego, rule="priority", kept=k, **kw)
                        put(name + sd, r, d)
                        r, d = f4.merge_files(toks, radar=R, rule="wbf", **kw)
                        put(name.replace("P:", "W:") + sd, r, d)
                    del R
                bad = {k: v for k, v in chk.items() if k != "keyframes" and v != len(toks)}
                checks[tag_of(b)] = chk
                json.dump(checks, open(checks_path, "w"), indent=1)
                json.dump(counts, open(counts_path, "w"), indent=1)
                if bad:
                    raise RuntimeError(f"{tag_of(b)}: a merge check failed: {chk}")
                n_files = len(glob.glob(os.path.join(out_dir, "*.json")))
                run.log(f"{tag_of(b)}: {len(toks)} keyframes, {n_files} result files merged in {(time.time() - t0) / 60:.1f} min; checks {chk}")
                del C, L, LC, extra, Lc, kept, kept_c, kept_l
                gc.collect()

            in_child(merge)
            counts, checks = json.load(open(counts_path)), json.load(open(checks_path))
            n_files = len(glob.glob(os.path.join(out_dir, "*.json")))
            t0 = time.time()
            # the devkit on a few files of the first blob, for the check of the point estimates
            if b == blobs[0]:
                cdir = os.path.join(res_root, "check_" + folder)
                shutil.rmtree(cdir, ignore_errors=True)
                os.makedirs(cdir)
                s0 = f"@s{seeds[0]}"
                for name in ("clean/RD" + s0, "clean/P:L+C+RD" + s0, "clean/W:L+C+RD" + s0, "clean/P:C+RD" + s0, "clean/W:L+RD" + s0, "clean/P:L+C"):
                    shutil.copyfile(os.path.join(out_dir, cfg_file(name) + ".json"), os.path.join(cdir, cfg_file(name) + ".json"))
                for mn in (0, 30):
                    stream(run, [sys.executable, os.path.join(HERE, "evaluate.py"), "--dataroot", args.dataroot, "--results", cdir,
                                 "--out", os.path.join(run.raw, "devkit", "eval_" + folder), "--min-range", str(mn), "--gt-scenes-from-results"],
                           keep=lambda l: not l.startswith(("Accumulating", "Calculating", "Saving", "Rendering")))
                shutil.rmtree(cdir)
            for old in glob.glob(os.path.join(match_dir, f"{folder}__*.npz")):
                os.remove(old)
            stream(run, [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "match", "--dataroot", args.dataroot, "--results-root", res_root,
                         "--out", match_dir, "--only", folder, "--gt-scenes-from-results",
                         "--workers", str(args.workers if len(toks) <= ONE_WORKER_ABOVE else 1)],
                   keep=lambda l: "already" not in l and "frames," not in l)
            shutil.rmtree(out_dir)
            open(done, "w").close()
            run.log(f"{tag_of(b)}: {n_files} files matched in {(time.time() - t0) / 60:.1f} min")
        # ---- the learning check: each seed on the sample of training scenes
        tfolder = "fused_s4train"
        if not os.path.exists(os.path.join(match_dir, f".{tfolder}.done")):
            out_dir = os.path.join(res_root, tfolder)
            shutil.rmtree(out_dir, ignore_errors=True)
            os.makedirs(out_dir)
            for s in seeds:
                src = os.path.join(det, f"RD_seed{s}_trainsub.json.gz")
                run.add_input(os.path.basename(os.path.normpath(args.train_run)) + f"/raw/detections/RD_seed{s}_trainsub.json.gz", src,
                              note="boxes of the radar detector on a sample of training scenes")
                res = json.load(gzip.open(src, "rt"))
                json.dump(res, open(os.path.join(out_dir, cfg_file(f"clean/RD@s{s}") + ".json"), "w"))
                del res
            for old in glob.glob(os.path.join(match_dir, f"{tfolder}__*.npz")):
                os.remove(old)
            stream(run, [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "match", "--dataroot", args.dataroot, "--results-root", res_root,
                         "--out", match_dir, "--only", tfolder, "--eval-set", "train", "--gt-scenes-from-results", "--workers", "1"],
                   keep=lambda l: "already" not in l)
            shutil.rmtree(out_dir)
            open(os.path.join(match_dir, f".{tfolder}.done"), "w").close()
        # ---- the plan: three populations, every system, every seed
        part = lambda name: dict(parts=[dict(folder=f"fused_s4b{b:02d}", config=cfg_file(name)) for b in blobs])
        systems = {n: part(n) for n in fixed}
        systems.update({f"{n}@s{s}": part(f"{n}@s{s}") for n in seeded for s in seeds})
        comps = []
        for a, b_, group in comparisons(seeded):
            for s in (seeds if (a in seeded or b_ in seeded) else [None]):
                sa = f"{a}@s{s}" if a in seeded else a
                sb = f"{b_}@s{s}" if b_ in seeded else b_
                comps.append(dict(kind="pair", a=sa, b=sb, group=group))
        first = f"fused_s4b{blobs[0]:02d}"
        s0 = f"@s{seeds[0]}"
        chk_names = ["clean/RD" + s0, "clean/P:L+C+RD" + s0, "clean/W:L+C+RD" + s0, "clean/P:C+RD" + s0, "clean/W:L+RD" + s0, "clean/P:L+C"]
        plan = dict(populations=[
            dict(name="val_all", slices=SLICES, systems=systems, comparisons=comps),
            dict(name="val_night", description_has="night", slices=SLICES, systems=systems, comparisons=comps),
            dict(name="val_rain", description_has="rain", slices=SLICES, systems=systems, comparisons=comps),
            dict(name="train_sample", slices=SLICES, comparisons=[],
                 systems={f"clean/RD@s{s}": dict(folder=tfolder, config=cfg_file(f"clean/RD@s{s}")) for s in seeds}),
            dict(name="check_" + tag_of(blobs[0]), slices=SLICES, comparisons=[],
                 systems={n: dict(folder=first, config=cfg_file(n), check=["eval_" + first + "/summary_{slice}_all.json", cfg_file(n)]) for n in chk_names})])
        plan_path = os.path.join(run.summary, "plan.json")
        json.dump(plan, open(plan_path, "w"), indent=1)
        stream(run, [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "boot", "--matches", match_dir, "--out", run.dir, "--pilot", os.path.join(run.raw, "devkit"),
                     "--plan", plan_path, "--B", str(args.B), "--seed", str(args.seed), "--workers", str(args.workers)])
        rows = list(csv.DictReader(open(os.path.join(run.summary, "check_against_devkit.csv"), newline="")))
        worst = max(float(r["abs_diff"]) for r in rows)
        frames_ok = all(r["frames_devkit"] == r["frames_this_run"] for r in rows)
        if len(rows) != len(chk_names) * len(SLICES) * 5 or worst > 1e-9 or not frames_ok:
            raise RuntimeError(f"the bootstrap code and the devkit disagree: {len(rows)} values, largest difference {worst:.2e}, frame counts equal: {frames_ok}")
        write_csv(os.path.join(run.summary, "merge_counts.csv"),
                  [dict(system=n, blob=bb, **d) for n, per in sorted(counts.items()) for bb, d in sorted(per.items())])
        json.dump(checks, open(os.path.join(run.summary, "merge_checks.json"), "w"), indent=1)
        import step4_tables
        out = step4_tables.build(run.dir, seeds)
        run.set("tables", out)
        run.finish(outputs_drive=run.dir, notes=f"{len(systems)} systems on {sum(len(v) for v in tokens.values())} validation keyframes of "
                                                f"{len(blobs)} blobs, {len(seeds)} seeds, B = {args.B}; {len(rows)} point estimates equal the devkit's "
                                                f"(largest difference {worst:.1e}); merge checks passed on every blob")
    except Exception as exc:
        run.finish(status="failed", notes=str(exc)[:300], outputs_drive=run.dir)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["data", "train", "score"])
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--slug", default=None)
    ap.add_argument("--notebook", default="colab/step4_radar_detector.ipynb")
    ap.add_argument("--dataroot", default="/content/data/nuscenes")
    ap.add_argument("--links", default="")
    ap.add_argument("--bins", default="/content/radar_input")
    ap.add_argument("--work", default="/content/work_step4")
    ap.add_argument("--mmdet3d", default="/content/mmdetection3d")
    ap.add_argument("--inputs", default="/content/inputs")
    ap.add_argument("--blobs", nargs="*", default=None)
    ap.add_argument("--parallel", type=int, default=2, help="data: blobs fetched at the same time")
    ap.add_argument("--sweeps", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="data: only the first N keyframes of each blob (test)")
    ap.add_argument("--check-keyframes", type=int, default=400)
    ap.add_argument("--data-run", default="")
    ap.add_argument("--train-run", default="")
    ap.add_argument("--mode", default="seeds", choices=["seeds", "time"])
    ap.add_argument("--seeds", nargs="*", default=["0", "1", "2", "3", "4"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--half-width", action="store_true")
    ap.add_argument("--no-amp", action="store_true", help="train: single precision throughout")
    ap.add_argument("--skip-val", action="store_true", help="train: a development run that reads no validation keyframe")
    ap.add_argument("--frames", type=int, default=0, help="train: first N keyframes of each info file; score: first N validation keyframes of each blob")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261206, help="seed of the resampling")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.blobs is None:
        args.blobs = [str(b) for b in (range(1, 11) if args.cmd == "data" else VAL_BLOBS)]
    args.slug = args.slug or {"data": "radar-data", "train": "radar-time" if args.mode == "time" else "radar-train", "score": "fusion-scored"}[args.cmd]
    {"data": cmd_data, "train": cmd_train, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
