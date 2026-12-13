"""Step 3 on every validation scene: the failure matrix of step3_run.py, one nuScenes blob at a time,
and the scoring pooled over the blobs.

A runtime holds one blob at a time, so the work is split into two commands. docs/STEP3_EXTENSION.md
states what is run on which blob, what has been seen before and what is expected; the systems, the
failure definitions, the comparisons and the verdict rules are those of docs/STEP3_PLAN.md.

  passes   One recorded run over a list of blobs. For each blob: fetch it, build the info file of
           its validation keyframes, run every (detector, condition) pass, build the late-fusion
           files that do not exist yet (the merge of fuse.py where a sensor is removed or the LiDAR
           degraded; radar velocity at a weight fixed in advance), score every file with the devkit,
           repeat the devkit's matching (bootstrap_ci.py match) and check the point estimates of the
           bootstrap code against the devkit. Finished stages are kept: a run is resumed with --run-id.

  pool     One recorded run on match tables only. The tables of every blob are joined system by
           system and the scenes are resampled together (bootstrap_ci.py boot), for all validation
           scenes, for the scenes outside blob 01 and for blob 01 again; then the two-part test.

Usage (the notebook colab/step3_all_validation.ipynb calls exactly this, from the MMDetection3D root):
  python scripts/step3_all_run.py passes --run-root RUNS --dataroot DATA --inputs INPUTS --work WORK \
      --ckpt-bf bf.pth --ckpt-bfl bfl.pth --ckpt-cp cp.pth --blobs 5 4 8 9
  python scripts/step3_all_run.py pool --run-root RUNS --dataroot DATA --work WORK \
      --sources RUNS/<passes run>/raw/matches INPUTS/matches_blob01.zip
"""
import argparse
import csv
import glob
import gzip
import hashlib
import json
import os
import pickle
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import zipfile

os.environ["MPLBACKEND"] = "Agg"

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from run_registry import Run, sha256  # noqa: E402
import bootstrap_ci  # noqa: E402
from step3_failures import CONDITIONS  # noqa: E402
import step3_run as s3  # noqa: E402

VAL_BLOBS = [1, 2, 3, 4, 5, 6, 8, 9, 10]                 # blob 07 holds no validation scene
# validation keyframes per blob, as counted in the earlier scene-bootstrap run on the late-fusion files
VAL_KEYFRAMES = {1: 914, 2: 317, 3: 475, 4: 276, 5: 243, 6: 1048, 8: 727, 9: 1417, 10: 602}
BLOB01_FOLDER = "fused_s3"                               # folder name in the match tables of the blob 01 run
PASSES = s3.PASSES + [("CP", "sw1", "sw1", "CP"), ("CP", "thin_pilot", "thinpilot", "CP")]
# late fusion with radar velocity under a degraded LiDAR: group -> (condition, blend weight). The weights
# are the ones fitted on the training frames of blob 01 in the earlier measurements; nothing is fitted here.
RADAR = {"sw1": ("sw1", 0.8), "thinpilot": ("thin_pilot", 0.1)}
PILOT_MEMBERS = {"LF": "L+C.json", "LFRv": "L+C+Rv.json", "CP": "L.json", "FCOS": "C.json"}
USES = {"BF": (True, True), "BFz": (True, True), "BFL": (False, True), "CP": (False, True), "FCOS": (True, False),
        "LF": (True, True), "LFRv": (True, True)}
SLICES = [bootstrap_ci.slice_tag(*s) for s in bootstrap_ci.DEFAULT_SLICES]
FETCH = {}


def tag_of(blob):
    return f"blob{blob:02d}"


def folder_of(blob):
    return BLOB01_FOLDER if blob == 1 else f"fused_s3b{blob:02d}"


def pilot_archive(blob):
    """(archive, folder inside it) of the late-fusion result files of one blob. Blob 10 was fused together with blob 01."""
    return ("fused_b1b10.tar.xz", "fused_b1b10") if blob == 10 else (f"fused_blob{blob:02d}.tar.xz", f"fused_blob{blob:02d}")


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


def gz_copy(src, dst):
    with open(src, "rb") as fi, gzip.open(dst + ".part", "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo, 1 << 22)
    os.replace(dst + ".part", dst)


def gunzip_copy(src, dst):
    with gzip.open(src, "rb") as fi, open(dst + ".part", "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 22)
    os.replace(dst + ".part", dst)


def same_but_velocity(a, b):
    key = lambda x: (x["detection_name"], round(x["detection_score"], 9), tuple(round(v, 6) for v in x["translation"]))
    return sorted(map(key, a)) == sorted(map(key, b))


# --------------------------------------------------------------------------------------
# data of one blob
# --------------------------------------------------------------------------------------
def _stream_extract(run, dataroot, url, what, exclude=()):
    """Download an archive and extract it as it arrives. The address travels in the environment and is
    never written to the log."""
    cmd = 'set -o pipefail; wget -qO- "$NUSC_URL" | tar -xzf - ' + " ".join(f"--exclude='{e}'" for e in exclude)
    for attempt in (1, 2, 3):
        proc = subprocess.Popen(cmd, shell=True, executable="/bin/bash", cwd=dataroot, env=dict(os.environ, NUSC_URL=url),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        FETCH["proc"] = proc
        out = proc.communicate()[0] or ""
        FETCH.pop("proc", None)
        if proc.returncode == 0:
            return
        run.log(f"{what}: download or extraction stopped (attempt {attempt}): {out.replace(url, '<address>').strip()[-200:]}")
    raise RuntimeError(f"{what}: the archive could not be fetched")


def fetch_meta(run, dataroot, links):
    if not os.path.isdir(os.path.join(dataroot, "v1.0-trainval")):
        t0 = time.time()
        _stream_extract(run, dataroot, links["meta"], "metadata")
        run.log(f"metadata fetched in {time.time() - t0:.0f} s")


def fetch_blob(run, dataroot, links, blob):
    """The sensor files of one blob. The camera images and LiDAR sweeps of the blob before are removed
    first; its LiDAR and radar keyframes stay, because the radar step of its scoring reads them."""
    full = os.path.join(dataroot, f".{tag_of(blob)}.full")
    if os.path.exists(full):
        return 0.0
    t0 = time.time()
    for m in glob.glob(os.path.join(dataroot, ".blob*.full")):
        os.remove(m)
    for d in glob.glob(os.path.join(dataroot, "samples", "CAM_*")) + [os.path.join(dataroot, "sweeps")]:
        shutil.rmtree(d, ignore_errors=True)
    if tag_of(blob) not in links:
        raise RuntimeError(f"no address for {tag_of(blob)} among the inputs")
    _stream_extract(run, dataroot, links[tag_of(blob)], tag_of(blob), exclude=("sweeps/CAM_*", "sweeps/RADAR_*"))
    open(full, "w").close()
    open(os.path.join(dataroot, f".{tag_of(blob)}.keyframes"), "w").close()
    seconds = time.time() - t0
    free = shutil.disk_usage(dataroot).free / 1e9
    run.log(f"{tag_of(blob)} fetched in {seconds / 60:.1f} min; {free:.0f} GB free on the data disk")
    return seconds


def build_infos(run, args, env, blob):
    keep = os.path.join(args.dataroot, f"nuscenes_infos_val.{tag_of(blob)}.pkl")
    cur = os.path.join(args.dataroot, "nuscenes_infos_val.pkl")
    if not os.path.exists(keep):
        s3.stream(run, [sys.executable, os.path.join(HERE, "step3_blob_infos.py"), args.dataroot, "v1.0-trainval", str(blob)],
                  cwd=args.mmdet3d, env=env, keep=lambda l: l.startswith("STEP3_INFOS") or "Error" in l)
        shutil.copyfile(cur, keep + ".part")
        os.replace(keep + ".part", keep)
    else:
        shutil.copyfile(keep, cur)
    frames = len(pickle.load(open(cur, "rb"))["data_list"])
    if frames != VAL_KEYFRAMES[blob]:
        raise RuntimeError(f"{tag_of(blob)}: the info file lists {frames} validation keyframes, {VAL_KEYFRAMES[blob]} expected")
    return frames


# --------------------------------------------------------------------------------------
# passes of one blob
# --------------------------------------------------------------------------------------
class Blob:
    def __init__(self, run, args, blob):
        self.blob, self.tag = blob, tag_of(blob)
        self.work = os.path.join(args.work, run.run_id, self.tag)
        self.det = os.path.join(self.work, "det")
        self.raw_det = os.path.join(run.raw, "detections", self.tag)
        self.results = os.path.join(args.work, run.run_id, "results")
        self.folder = os.path.join(self.results, folder_of(blob))
        self.record = os.path.join(run.raw, "blobs", self.tag + ".json")
        for d in (self.det, self.raw_det, os.path.dirname(self.record)):
            os.makedirs(d, exist_ok=True)

    def passes_complete(self, passes):
        return all(os.path.exists(os.path.join(self.raw_det, f"{m}_{c}.json.gz")) and
                   os.path.exists(os.path.join(self.raw_det, f"{m}_{c}.info.json")) for m, c, _, _ in passes)

    def radar_complete(self):
        return all(os.path.exists(os.path.join(self.raw_det, f"LFRv_{c}.json.gz")) for c, _ in RADAR.values())

    def done(self):
        return os.path.exists(self.record)


def extract_pilot(run, args, blob):
    """The existing late-fusion files of one blob, out of their archive. Returns member name -> path."""
    arch, inner = pilot_archive(blob)
    src = os.path.join(args.inputs, arch)
    dest = os.path.join(args.work, "pilot")
    os.makedirs(dest, exist_ok=True)
    run.add_input(arch, src, note="result files of the earlier late-fusion measurements")
    want = {f"{inner}/{m}" for m in PILOT_MEMBERS.values()}
    marker = os.path.join(dest, "." + arch + ".done")
    if not os.path.exists(marker):
        with tarfile.open(src, "r:xz") as tf:
            tf.extractall(dest, members=[m for m in tf.getmembers() if m.name in want])
        open(marker, "w").close()
    return {k: os.path.join(dest, inner, m) for k, m in PILOT_MEMBERS.items()}


def run_pass(run, args, env, ckpt, b, model, cond):
    out = os.path.join(b.det, f"{model}_{cond}.json")
    gz = os.path.join(b.raw_det, f"{model}_{cond}.json.gz")
    info_path = os.path.join(b.raw_det, f"{model}_{cond}.info.json")
    if os.path.exists(gz) and os.path.exists(info_path):
        if not os.path.exists(out):                    # a resumed run on a new machine
            gunzip_copy(gz, out)
        return json.load(open(info_path)), False
    s3.stream(run, [sys.executable, os.path.join(HERE, "step3_infer.py"), "infer", "--cfg", s3.CFG[model], "--ckpt", ckpt[model],
                    "--condition", cond, "--dataroot", args.dataroot, "--out", out,
                    "--work-dir", os.path.join(b.work, "mm", f"{model}_{cond}"), "--frames", str(args.frames),
                    "--seed", str(args.infer_seed), "--workers", str(min(args.workers, 4))],
              cwd=args.mmdet3d, env=env,
              keep=lambda l: l.startswith("STEP3_INFER") or any(w in l for w in ("Error", "error", "unexpected key", "missing keys",
                                                                                "size mismatch", "do not match exactly")))
    gz_copy(out, gz)
    shutil.copyfile(os.path.splitext(out)[0] + ".info.json", info_path)       # written last: marks the pass as finished
    return json.load(open(info_path)), True


def gate(bfl, cp, where):
    if bfl < 0.8 * cp:
        raise RuntimeError(f"{where}: BEVFusion-L scores mAP {bfl:.3f} against CenterPoint's {cp:.3f} on the same keyframes: "
                           "its detections are not valid (build or checkpoint loading)")


def early_gate(run, args, b, pilot):
    """After the first two passes of a run: is BEVFusion's LiDAR-only model a working detector here?"""
    folder = os.path.join(b.work, "gate", "fused_gate")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    bfl = s3.read_results(os.path.join(b.det, "BFL_clean.json"))
    cp = s3.read_results(pilot["CP"])
    tokens = sorted(set(bfl) & set(cp))
    s3.write_results(os.path.join(folder, "clean-BFL.json"), {t: bfl[t] for t in tokens}, False, True)
    s3.write_results(os.path.join(folder, "clean-CP.json"), {t: cp[t] for t in tokens}, False, True)
    del bfl, cp
    out = os.path.join(run.raw, "devkit", f"gate_{b.tag}")
    s3.stream(run, [sys.executable, os.path.join(HERE, "evaluate.py"), "--dataroot", args.dataroot, "--results", folder, "--out", out,
                    "--gt-scenes-from-results"], keep=lambda l: not l.startswith(("Accumulating", "Calculating", "Saving", "Rendering")))
    q = json.load(open(os.path.join(out, "summary_min0_max0_all.json")))
    run.log(f"{b.tag}, first check after two passes: BEVFusion-L mAP {q['clean-BFL']['mAP']:.3f}, CenterPoint mAP {q['clean-CP']['mAP']:.3f} "
            f"on {len(tokens)} keyframes")
    gate(q["clean-BFL"]["mAP"], q["clean-CP"]["mAP"], b.tag)
    shutil.rmtree(folder, ignore_errors=True)


def audit(run, args, env, b, passes):
    rows = []
    audit_dir = os.path.join(run.raw, "audit", b.tag)
    os.makedirs(audit_dir, exist_ok=True)
    for model, cond in sorted({(m, c) for m, c, _, _ in passes if c != "clean" and m != "BFL"}):
        out = os.path.join(audit_dir, f"{model}_{cond}.csv")
        if not os.path.exists(out):
            s3.stream(run, [sys.executable, os.path.join(HERE, "step3_infer.py"), "audit", "--cfg", s3.CFG[model], "--condition", cond,
                            "--dataroot", args.dataroot, "--out", out, "--frames", str(args.audit_frames), "--seed", str(args.infer_seed)],
                      cwd=args.mmdet3d, env=env, keep=lambda l: l.startswith("STEP3_AUDIT"))
        r = list(csv.DictReader(open(out, newline="")))
        kept = [float(x["points_kept_fraction"]) for x in r]
        imax = [float(x[f"image_max_{cond}"]) for x in r if x.get(f"image_max_{cond}") not in (None, "")]
        rows.append(dict(blob=b.blob, model=model, condition=cond, definition=CONDITIONS[cond]["text"], keyframes=len(r),
                         points_kept_min=min(kept), points_kept_mean=sum(kept) / len(kept), points_kept_max=max(kept),
                         points_clean_mean=sum(float(x["points_clean"]) for x in r) / len(r),
                         image_max_under_failure=max(imax) if imax else ""))
    return rows


# --------------------------------------------------------------------------------------
# scoring of one blob
# --------------------------------------------------------------------------------------
def score_blob(run, args, env, b, passes, timings):
    t0 = time.time()
    pilot = extract_pilot(run, args, b.blob)
    for m, c, _, _ in passes:                      # detection files back from their archives on a new machine
        out = os.path.join(b.det, f"{m}_{c}.json")
        if not os.path.exists(out):
            gunzip_copy(os.path.join(b.raw_det, f"{m}_{c}.json.gz"), out)

    # ---- radar velocity under a degraded LiDAR, at a weight fixed in advance
    radar_seconds = time.time()
    have_cp = {c for m, c, _, _ in passes if m == "CP"}
    radar = {g: (c, a) for g, (c, a) in RADAR.items() if c in have_cp}
    for g, (cond, a) in radar.items():
        out = os.path.join(b.det, f"LFRv_{cond}.json")
        gz = os.path.join(b.raw_det, f"LFRv_{cond}.json.gz")
        if os.path.exists(gz):
            if not os.path.exists(out):
                gunzip_copy(gz, out)
            continue
        tmp = os.path.join(b.work, f"fuse_{cond}")
        shutil.rmtree(tmp, ignore_errors=True)
        s3.stream(run, [sys.executable, os.path.join(HERE, "fuse_fixed.py"), "--dataroot", args.dataroot,
                        "--lidar", os.path.join(b.det, f"CP_{cond}.json"), "--camera", pilot["FCOS"], "--out", tmp,
                        "--split", "val", "--blend-a", str(a)], keep=lambda l: "keyframes" in l or "Error" in l)
        os.replace(os.path.join(tmp, "L+C+Rv.json"), out)
        shutil.rmtree(tmp, ignore_errors=True)
        gz_copy(out, gz)
    radar_seconds = time.time() - radar_seconds

    # ---- one results folder, every file on the same keyframes (one file in memory at a time)
    shutil.rmtree(b.folder, ignore_errors=True)
    os.makedirs(b.folder)
    source = {(g, n): (os.path.join(b.det, f"{m}_{c}.json"), "detector pass of this run") for m, c, g, n in passes}
    source.update({("clean", k): (p, "existing late-fusion file") for k, p in pilot.items()})
    source.update({(g, "LFRv"): (os.path.join(b.det, f"LFRv_{c}.json"), f"radar velocity blended at the fixed weight {a} (fuse_fixed.py)")
                   for g, (c, a) in radar.items()})
    ref_tokens = set(s3.read_results(source[("clean", "BF")][0]))
    late = s3.read_results(source[("clean", "LF")][0])
    late_tokens = set(late)
    tokens = sorted(ref_tokens & late_tokens)
    counts = dict(detector_keyframes=len(ref_tokens), late_fusion_file_keyframes=len(late_tokens), common=len(tokens))
    run.log(f"{b.tag} keyframes: {counts}")
    if not tokens or not ref_tokens <= late_tokens or (not args.frames and len(tokens) != VAL_KEYFRAMES[b.blob]):
        raise RuntimeError(f"{b.tag}: the detector passes and the late-fusion files do not cover the same keyframes: {counts}")
    files = {}

    def put(g, n, r, origin):
        missing = len(set(tokens) - set(r))
        if missing:
            raise RuntimeError(f"{b.tag} {g}/{n} lacks {missing} of the common keyframes")
        path = os.path.join(b.folder, f"{g}-{n}.json")
        s3.write_results(path, {t: r[t] for t in tokens}, *USES[n])
        files[f"{g}/{n}"] = dict(file=os.path.basename(path), bytes=os.path.getsize(path), sha256=sha256(path),
                                 boxes=sum(len(r[t]) for t in tokens), source=origin)

    merged = "merged in this run with the late fusion's rule"
    lidar_clean = s3.read_results(source[("clean", "CP")][0])
    camera = s3.read_results(source[("clean", "FCOS")][0])
    again = s3.late_merge(lidar_clean, camera, tokens)      # the merge function reproduces the late-fusion file that exists
    same = sum(s3.same_boxes(again[t], late[t]) for t in tokens)
    run.log(f"{b.tag}: the merge of the existing LiDAR and camera boxes equals the existing late-fusion file in {same} of {len(tokens)} keyframes")
    del again, late
    no_cam = s3.late_merge(lidar_clean, {}, tokens)
    cam_gone_is_lidar = sum(s3.same_boxes(no_cam[t], lidar_clean[t]) for t in tokens)
    put("camgone", "LF", no_cam, merged)
    del no_cam, lidar_clean
    put("lidargone", "LF", s3.late_merge({}, camera, tokens), merged)
    radar_same = {}
    for g in ("sw1", "thinpilot", "thin25"):
        cond = {"sw1": "sw1", "thinpilot": "thin_pilot", "thin25": "thin25"}[g]
        if (g, "CP") not in source:
            continue
        lf = s3.late_merge(s3.read_results(source[(g, "CP")][0]), camera, tokens)
        put(g, "LF", lf, merged)
        if g in radar:                 # the radar file holds the same boxes as the merge; only velocities differ
            rv = s3.read_results(source[(g, "LFRv")][0])
            radar_same[cond] = sum(same_but_velocity(lf[t], rv.get(t, [])) for t in tokens)
            del rv
        del lf
    del camera
    for (g, n), (path, origin) in sorted(source.items()):
        put(g, n, s3.read_results(path), origin)
    assembly = dict(keyframes=counts, merge_reproduces_existing_file_keyframes=same,
                    late_fusion_without_cameras_equals_lidar_boxes_keyframes=cam_gone_is_lidar,
                    radar_file_holds_the_merged_boxes_keyframes=radar_same)
    if same != len(tokens) or cam_gone_is_lidar != len(tokens) or any(v != len(tokens) for v in radar_same.values()):
        raise RuntimeError(f"{b.tag}: a late-fusion file is not what the merge gives: {assembly}")

    # ---- the devkit on every file, the checkpoint check, the matching, the point estimates against the devkit
    eval_name = f"eval_s3b{b.blob:02d}"
    devkit = os.path.join(run.raw, "devkit")
    for mn in (0, 30):
        if not os.path.exists(os.path.join(devkit, eval_name, f"summary_min{mn}_max0_all.json")):
            s3.stream(run, [sys.executable, os.path.join(HERE, "evaluate.py"), "--dataroot", args.dataroot, "--results", b.folder,
                            "--out", os.path.join(devkit, eval_name), "--min-range", str(mn), "--gt-scenes-from-results"],
                      keep=lambda l: not l.startswith(("Accumulating", "Calculating", "Saving", "Rendering")))
    full = json.load(open(os.path.join(devkit, eval_name, "summary_min0_max0_all.json")))
    check = dict(BEVFusion_L_mAP=round(full["clean-BFL"]["mAP"], 4), CenterPoint_mAP=round(full["clean-CP"]["mAP"], 4),
                 rule="BEVFusion-L mAP at least 0.8 x CenterPoint mAP")
    gate(full["clean-BFL"]["mAP"], full["clean-CP"]["mAP"], b.tag)
    match_dir = os.path.join(run.raw, "matches")
    for old in glob.glob(os.path.join(match_dir, f"{folder_of(b.blob)}__*.npz")):
        os.remove(old)
    s3.stream(run, [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "match", "--dataroot", args.dataroot, "--results-root", b.results,
                    "--out", match_dir, "--only", folder_of(b.blob), "--gt-scenes-from-results", "--workers", "1"])
    plan = dict(populations=[dict(
        name=b.tag, slices=[list(s) for s in bootstrap_ci.DEFAULT_SLICES],
        systems={k: dict(folder=folder_of(b.blob), config=os.path.splitext(v["file"])[0],
                         check=[eval_name + "/summary_{slice}_all.json", os.path.splitext(v["file"])[0]]) for k, v in sorted(files.items())},
        comparisons=[])])
    chk = os.path.join(run.raw, "check", b.tag)
    shutil.rmtree(chk, ignore_errors=True)
    os.makedirs(chk)
    plan_path = os.path.join(chk, "plan.json")
    json.dump(plan, open(plan_path, "w"), indent=1)
    # a few resamples only: this call is for the point estimates (every scene once), not for intervals
    s3.stream(run, [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "boot", "--matches", match_dir, "--out", chk, "--pilot", devkit,
                    "--plan", plan_path, "--B", "20", "--seed", str(args.seed), "--workers", "1", "--redo"])
    rows = list(csv.DictReader(open(os.path.join(chk, "summary", "check_against_devkit.csv"), newline="")))
    if len(rows) != len(files) * len(SLICES) * 5:
        raise RuntimeError(f"{b.tag}: {len(rows)} point estimates were checked against the devkit, {len(files) * len(SLICES) * 5} expected")
    worst = max(float(r["abs_diff"]) for r in rows)
    frames_ok = all(r["frames_devkit"] == r["frames_this_run"] for r in rows)
    if worst > 1e-9 or not frames_ok:
        raise RuntimeError(f"{b.tag}: the bootstrap code and the devkit disagree (largest difference {worst:.2e}; frame counts equal: {frames_ok})")
    pops = list(csv.DictReader(open(os.path.join(chk, "summary", "populations.csv"), newline="")))
    record = dict(blob=b.blob, keyframes=len(tokens), scenes=int(pops[0]["scenes"]), result_files=files, assembly=assembly,
                  checkpoint_check=check,
                  check_against_devkit=dict(values=len(rows), largest_abs_diff=worst, frame_counts_equal=frames_ok),
                  devkit_full_range={k: dict(mAP=full[os.path.splitext(v["file"])[0]]["mAP"], NDS=full[os.path.splitext(v["file"])[0]]["NDS"],
                                             mAVE=full[os.path.splitext(v["file"])[0]]["mAVE"]) for k, v in sorted(files.items())},
                  seconds=dict(timings, radar_fusion=round(radar_seconds, 1), scoring=round(time.time() - t0, 1)))
    with open(b.record + ".part", "w") as fh:
        json.dump(record, fh, indent=1)
    os.replace(b.record + ".part", b.record)
    run.log(f"{b.tag} scored: {len(tokens)} keyframes in {record['scenes']} scenes, {len(files)} result files, "
            f"{len(rows)} values equal the devkit's to {worst:.1e}; BEVFusion mAP {full['clean-BF']['mAP']:.3f}, "
            f"its LiDAR-only model {full['clean-BFL']['mAP']:.3f}, CenterPoint {full['clean-CP']['mAP']:.3f}, "
            f"late fusion {full['clean-LF']['mAP']:.3f}; scoring took {(time.time() - t0) / 60:.1f} min")


def write_passes_summary(run, blobs, pass_rows, audit_rows):
    write_csv(os.path.join(run.summary, "detector_passes.csv"), pass_rows)
    write_csv(os.path.join(run.summary, "condition_audit.csv"), audit_rows)
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(run.raw, "blobs", "blob*.json")))]
    recs = [r for r in recs if r["blob"] in blobs]
    write_csv(os.path.join(run.summary, "blobs.csv"), [dict(
        blob=r["blob"], keyframes=r["keyframes"], scenes=r["scenes"], result_files=len(r["result_files"]),
        merge_reproduces_existing_file_keyframes=r["assembly"]["merge_reproduces_existing_file_keyframes"],
        late_fusion_without_cameras_equals_lidar_boxes_keyframes=r["assembly"]["late_fusion_without_cameras_equals_lidar_boxes_keyframes"],
        radar_file_holds_the_merged_boxes_keyframes=json.dumps(r["assembly"]["radar_file_holds_the_merged_boxes_keyframes"]),
        BEVFusion_L_mAP=r["checkpoint_check"]["BEVFusion_L_mAP"], CenterPoint_mAP=r["checkpoint_check"]["CenterPoint_mAP"],
        devkit_values_checked=r["check_against_devkit"]["values"], largest_abs_diff=r["check_against_devkit"]["largest_abs_diff"],
        **{f"seconds_{k}": v for k, v in r["seconds"].items()}) for r in recs])
    write_csv(os.path.join(run.summary, "devkit_full_range.csv"),
              [dict(blob=r["blob"], system=k, **v) for r in recs for k, v in r["devkit_full_range"].items()])
    rows = []
    for r in recs:
        p = os.path.join(run.raw, "check", tag_of(r["blob"]), "summary", "check_against_devkit.csv")
        rows += list(csv.DictReader(open(p, newline="")))
    write_csv(os.path.join(run.summary, "check_against_devkit.csv"), rows)
    return recs


def cmd_passes(args):
    blobs = [int(x) for x in args.blobs]
    bad = [x for x in blobs if x not in VAL_BLOBS or x == 1]
    if bad:
        raise SystemExit(f"blobs {bad}: blob 01 has its own run (step3_run.py) and blob 07 holds no validation scene")
    ckpt = {"BF": args.ckpt_bf, "BFL": args.ckpt_bfl, "CP": args.ckpt_cp}
    passes = [p for p in PASSES if not args.only_passes or f"{p[0]}:{p[1]}" in args.only_passes]
    settings = dict(blobs=blobs, frames=args.frames or "all", split="val", eval_config="detection_cvpr_2019",
                    conditions={c: CONDITIONS[c]["text"] for c in sorted({p[1] for p in passes})},
                    systems=s3.SYSTEMS, groups=s3.GROUPS, passes=[f"{m}:{c}" for m, c, _, _ in passes],
                    late_fusion_files="clean/LF, clean/LFRv, clean/CP and clean/FCOS from the existing archive of each blob; every other "
                                      "late-fusion file is built in this run",
                    late_fusion_merge="LiDAR-primary, fuse.nms_center, raw scores, at most 500 boxes per keyframe",
                    radar_velocity_under_degraded_lidar={g: dict(condition=c, blend_weight=a, fitted="on the training frames of blob 01, earlier; fixed here")
                                                         for g, (c, a) in RADAR.items()},
                    audit="on the first blob of the run", range_slices=SLICES,
                    check_resamples=20, plan="docs/STEP3_PLAN.md", extension="docs/STEP3_EXTENSION.md")
    run = Run(args.run_root, step=3, slug=args.slug, gap="Gap 1; D5b",
              description="Step 3 on the validation keyframes of further blobs, one blob at a time: BEVFusion (camera + LiDAR, public "
                          "checkpoint, inference only), its LiDAR-only model and CenterPoint with all sensors and under five sensor "
                          "failures; the late-fusion files built with the existing merge; devkit and match tables per blob. "
                          "The pooled scoring is a separate run.",
              notebook=args.notebook, repo_dir=REPO, settings=settings, seeds={"check_bootstrap": args.seed, "detector_passes": args.infer_seed},
              blobs=blobs, run_id=args.run_id)
    try:
        mm = args.mmdet3d
        env = dict(os.environ, PYTHONPATH=f"{mm}{os.pathsep}{HERE}", MPLBACKEND="Agg")
        for doc in ("STEP3_PLAN.md", "STEP3_EXTENSION.md"):
            run.add_input(os.path.basename(REPO) + "/docs/" + doc, os.path.join(REPO, "docs", doc),
                          note="definitions, comparisons, verdict rules and expectations, committed before the run")
        addresses = json.loads(args.checkpoint_addresses)
        for path in ckpt.values():
            run.add_checkpoint(os.path.basename(path), path, addresses.get(os.path.basename(path)))
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        run.log(f"GPU: {gpu or 'none'}; blobs {blobs}; mode: {args.frames or 'all'} keyframes per blob")
        links = json.load(open(args.links)) if args.links and os.path.exists(args.links) else {}
        os.makedirs(args.dataroot, exist_ok=True)
        fetch_meta(run, args.dataroot, links)
        s3.ensure_ops(run, mm, env)

        pass_path = os.path.join(run.raw, "pass_rows.json")
        audit_path = os.path.join(run.raw, "audit_rows.json")
        pass_rows = json.load(open(pass_path)) if os.path.exists(pass_path) else []
        audit_rows = json.load(open(audit_path)) if os.path.exists(audit_path) else []
        pending, first = None, True
        for blob in blobs:
            b = Blob(run, args, blob)
            if b.done():
                run.log(f"{b.tag}: already scored in this run")
                continue
            need_passes = not b.passes_complete(passes)
            here = os.path.exists(os.path.join(args.dataroot, f".{b.tag}.full"))
            need_data = not here and (need_passes or (not b.radar_complete() and
                                                       not os.path.exists(os.path.join(args.dataroot, f".{b.tag}.keyframes"))))
            box, th = {}, None
            if need_data:
                def work(blob=blob):
                    try:
                        box["seconds"] = fetch_blob(run, args.dataroot, links, blob)
                    except BaseException as exc:      # reported by the main thread
                        box["error"] = exc
                th = threading.Thread(target=work, daemon=True)
                th.start()
            if pending is not None:                   # the blob before is scored while this one arrives
                score_blob(run, args, env, *pending)
                write_passes_summary(run, blobs, pass_rows, audit_rows)
                pending = None
            if th is not None:
                th.join()
                if "error" in box:
                    raise box["error"]
            timings = dict(fetch=round(box.get("seconds", 0.0), 1))
            if need_passes:
                t0 = time.time()
                build_infos(run, args, env, blob)
                timings["infos"] = round(time.time() - t0, 1)
                if first and args.audit_frames > 0 and not any(r["blob"] == blob for r in audit_rows):
                    audit_rows += audit(run, args, env, b, passes)
                    json.dump(audit_rows, open(audit_path, "w"))
                t0 = time.time()
                for i, (model, cond, group, name) in enumerate(passes):
                    info, ran = run_pass(run, args, env, ckpt, b, model, cond)
                    out = os.path.join(b.det, f"{model}_{cond}.json")
                    pass_rows = [r for r in pass_rows if (r["blob"], r["model"], r["condition"]) != (blob, model, cond)]
                    pass_rows.append(dict(blob=blob, model=model, condition=cond, group=group, system=name, keyframes=info["keyframes"],
                                          test_loop_seconds=info["test_loop_seconds"], seconds_per_keyframe=info["seconds_per_keyframe"],
                                          model_type=info["model_type"], pipeline=" > ".join(info["pipeline"]),
                                          bytes=os.path.getsize(out), sha256=sha256(out)))
                    json.dump(pass_rows, open(pass_path, "w"))
                    run.log(f"{b.tag} pass {model}:{cond}: {info['keyframes']} keyframes, {info['seconds_per_keyframe']} s per keyframe"
                            + ("" if ran else " (kept from before)"))
                    if first and i == 1 and {"BF:clean", "BFL:clean"} <= {f"{m}:{c}" for m, c, _, _ in passes[:2]}:
                        early_gate(run, args, b, extract_pilot(run, args, blob))
                timings["passes"] = round(time.time() - t0, 1)
                write_csv(os.path.join(run.summary, "detector_passes.csv"), pass_rows)
            first = False
            pending = (b, passes, timings)
        if pending is not None:
            score_blob(run, args, env, *pending)
        recs = write_passes_summary(run, blobs, pass_rows, audit_rows)
        run.set("blobs_scored", {tag_of(r["blob"]): dict(keyframes=r["keyframes"], scenes=r["scenes"], assembly=r["assembly"],
                                                         checkpoint_check=r["checkpoint_check"], check_against_devkit=r["check_against_devkit"],
                                                         seconds=r["seconds"]) for r in recs})
        frames = sum(r["keyframes"] for r in recs)
        listed = " ".join("%02d" % r["blob"] for r in recs)
        run.finish(outputs_drive=run.dir,
                   notes=f"blobs {listed}: {frames} keyframes, {len(passes)} detector passes per blob, "
                         f"{sum(r['check_against_devkit']['values'] for r in recs)} point estimates equal the devkit's; "
                         "match tables for the pooled run; no interval is computed here")
    except BaseException as exc:
        import traceback
        proc = FETCH.get("proc")
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        run.log("FAILED: " + traceback.format_exc())
        run.finish(status="failed", notes=str(exc)[:300], outputs_drive=run.dir)
        raise


# --------------------------------------------------------------------------------------
# pooled scoring
# --------------------------------------------------------------------------------------
def gather_tables(run, sources, match_dir):
    os.makedirs(match_dir, exist_ok=True)
    for src in sources:
        if os.path.isdir(src):
            names = sorted(n for n in os.listdir(src) if n.endswith(".npz") and ".part" not in n)
            digest = hashlib.sha256()
            for n in names:
                dst = os.path.join(match_dir, n)
                if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(os.path.join(src, n)):
                    shutil.copyfile(os.path.join(src, n), dst + ".part")
                    os.replace(dst + ".part", dst)
                digest.update(f"{n} {sha256(dst)}\n".encode())
            label = "/".join(os.path.abspath(src).replace(os.sep, "/").split("/")[-3:])
            entry = dict(name=label, files=len(names), sha256_of_listing=digest.hexdigest(), note="match tables of a passes run on this machine")
            if not any(e.get("name") == label and e.get("sha256_of_listing") == entry["sha256_of_listing"] for e in run.manifest["inputs"]):
                run.manifest["inputs"].append(entry)
                run.save()
        else:
            run.add_input(os.path.basename(src), src, note="archive of match tables")
            with zipfile.ZipFile(src) as z:
                for m in z.namelist():
                    if m.endswith(".npz"):
                        dst = os.path.join(match_dir, os.path.basename(m))
                        with z.open(m) as fi, open(dst + ".part", "wb") as fo:
                            shutil.copyfileobj(fi, fo, 1 << 22)
                        os.replace(dst + ".part", dst)


def two_part_table(comparisons_csv, out_csv, constructed_equal):
    """The verdicts of docs/STEP3_PLAN.md, per population: part 1 is met against a single sensor when the 95 %
    interval of (fusion minus that sensor) lies above zero; part 2 is failed when the interval of (fusion
    with a sensor gone minus the remaining sensor alone) lies below zero."""
    rows = []
    for r in csv.DictReader(open(comparisons_csv, newline="")):
        wanted = ("mAP", "NDS") if r["range"] == "min0_max0" else ("mAP_present",)
        if not r.get("group", "").startswith(("part1", "part2")) or r["metric"] not in wanted or r["kind"] != "pair":
            continue
        a, b = r["comparison"].split(" minus ")
        lo, hi = float(r["ci_low"]), float(r["ci_high"])
        part = 1 if r["group"].startswith("part1") else 2
        if (a, b) in constructed_equal.get(r["population"], set()):
            verdict = "equal by construction"
        elif part == 1:
            verdict = "beats it" if lo > 0 else ("worse" if hi < 0 else "no difference shown")
        else:
            verdict = "worse" if hi < 0 else ("better" if lo > 0 else "no loss shown")
        family = "late fusion" if a.split("/")[1].startswith("LF") else "BEVFusion"
        rows.append(dict(population=r["population"], fusion=family, part=part, fused_system=a, reference=b,
                         reference_family="same family" if (family == "late fusion") == (b.split("/")[1] in ("CP", "FCOS")) else "other family",
                         range=r["range"], metric=r["metric"], scenes=r["scenes"], frames=r["frames"],
                         fused=r["with_change"], reference_value=r["base"], diff=r["diff"], ci_low=r["ci_low"], ci_high=r["ci_high"],
                         p=r["p"], few_scenes=r["few_scenes"], verdict=verdict))
    rows.sort(key=lambda x: (x["population"], x["range"], x["fusion"], x["part"], x["fused_system"], x["reference"], x["metric"]))
    write_csv(out_csv, rows)
    return rows


def cmd_pool(args):
    import numpy as np
    settings = dict(eval_config="detection_cvpr_2019", systems=s3.SYSTEMS, groups=s3.GROUPS, B=args.B, resampling_unit="scene",
                    interval="95 % percentile", test="two-sided paired bootstrap, centred", exploratory_adjustment="Benjamini-Hochberg",
                    primary_hypotheses="none: every comparison is estimation", range_slices=SLICES,
                    pooling="the match tables of the blobs are joined system by system, in ascending blob number; scenes are resampled "
                            "over the whole population, not within blobs",
                    two_part_rule="part 1 met when the interval of (fusion minus single sensor) lies above zero; "
                                  "part 2 failed when the interval of (fusion with a sensor gone minus the remaining sensor) lies below zero",
                    plan="docs/STEP3_PLAN.md", extension="docs/STEP3_EXTENSION.md")
    run = Run(args.run_root, step=3, slug=args.slug, gap="Gap 1; D5b",
              description="Step 3 pooled over validation blobs: scene bootstrap of BEVFusion and the late fusion with all sensors and under "
                          "five sensor failures, from the match tables of the per-blob runs; two-part test of fusion against single "
                          "sensors for all validation scenes, for the scenes outside blob 01 and for blob 01. Estimation.",
              notebook=args.notebook, repo_dir=REPO, settings=settings, seeds={"bootstrap": args.seed}, blobs=VAL_BLOBS, run_id=args.run_id)
    try:
        for doc in ("STEP3_PLAN.md", "STEP3_EXTENSION.md"):
            run.add_input(os.path.basename(REPO) + "/docs/" + doc, os.path.join(REPO, "docs", doc),
                          note="definitions, comparisons, verdict rules and expectations, committed before the run")
        match_dir = os.path.join(run.raw, "matches")
        gather_tables(run, args.sources, match_dir)

        # ---- what is there: blob by blob, system by system
        found = {}
        for path in sorted(glob.glob(os.path.join(match_dir, "*.npz"))):
            folder, config, sl = os.path.basename(path)[:-4].split("__")
            found.setdefault(folder, {}).setdefault(config, set()).add(sl)
        blobs = [b for b in VAL_BLOBS if folder_of(b) in found]
        configs = sorted(c for c in found[folder_of(blobs[0])] if all(set(SLICES) <= found[folder_of(b)].get(c, set()) for b in blobs))
        inventory, frames_of, scenes_of = [], {}, {}
        for b in blobs:
            for c in sorted(found[folder_of(b)]):
                for sl in SLICES:
                    z = np.load(os.path.join(match_dir, f"{folder_of(b)}__{c}__{sl}.npz"))
                    meta = json.loads(str(z["meta"]))
                    inventory.append(dict(blob=b, folder=folder_of(b), system=c.replace("-", "/", 1), range=sl, frames=meta["frames"],
                                          scenes=len(set(z["scene"].tolist())), boxes=meta["boxes"], source_bytes=meta["source_bytes"],
                                          source_sha256=meta["source_sha256"], in_every_blob=c in configs))
                    frames_of.setdefault(b, set()).add(meta["frames"])
                    scenes_of.setdefault(b, set()).update(z["scene"].tolist())
                    if not set(z["blob"].tolist()) <= {b}:
                        raise RuntimeError(f"{folder_of(b)}/{c}: keyframes of blobs {sorted(set(z['blob'].tolist()))} in a table of blob {b}")
        write_csv(os.path.join(run.summary, "match_tables.csv"), inventory)
        for b in blobs:
            if len(frames_of[b]) != 1 or (not args.allow_partial and frames_of[b] != {VAL_KEYFRAMES[b]}):
                raise RuntimeError(f"blob {b:02d}: match tables on {sorted(frames_of[b])} keyframes, {VAL_KEYFRAMES[b]} expected")
        if not args.allow_partial and blobs != VAL_BLOBS:
            raise RuntimeError(f"match tables for blobs {blobs} only; all of {VAL_BLOBS} are needed")
        run.log(f"match tables: blobs {blobs}, {len(configs)} systems present in every blob, "
                f"{sum(next(iter(frames_of[b])) for b in blobs)} keyframes in {sum(len(scenes_of[b]) for b in blobs)} scenes")

        def identical(b, c1, c2):
            for sl in SLICES:
                z1, z2 = (np.load(os.path.join(match_dir, f"{folder_of(b)}__{c}__{sl}.npz")) for c in (c1, c2))
                if any(not np.array_equal(z1[k], z2[k]) for k in ("cls", "tok", "conf", "tp", "m_idx", "npos", "tokens")):
                    return False
                if not np.array_equal(z1["m_err"], z2["m_err"], equal_nan=True):      # an undefined attribute error is stored as NaN
                    return False
            return True

        # the late fusion without cameras is its LiDAR detector when the two match tables are the same, blob by blob
        cam_gone_same = [b for b in blobs if {"camgone-LF", "clean-CP"} <= set(found[folder_of(b)]) and identical(b, "camgone-LF", "clean-CP")]
        run.log(f"late fusion without cameras: match tables identical to CenterPoint's in blobs {cam_gone_same}")

        # ---- populations
        devkit = os.path.join(run.raw, "devkit")
        os.makedirs(devkit, exist_ok=True)
        have = {c.replace("-", "/", 1) for c in configs}
        comps = s3.plan_comparisons(have)
        pops, members = [], {}

        def population(name, which, check=None):
            members[name] = which
            systems = {}
            for c in configs:
                e = dict(parts=[dict(folder=folder_of(b), config=c) for b in which])
                if check:
                    e["check"] = [check + "/summary_{slice}_all.json", c]
                systems[c.replace("-", "/", 1)] = e
            pops.append(dict(name=name, slices=[list(s) for s in bootstrap_ci.DEFAULT_SLICES], systems=systems, comparisons=comps))

        population("val_all", blobs)
        if 1 in blobs and len(blobs) > 1:
            population("val_not_blob01", [b for b in blobs if b != 1])
            population("blob01", [1])

        # ---- does joining tables give what the devkit gives on one file? Two blobs of this machine, merged and scored.
        chk_blobs = [int(x) for x in args.check_blobs]
        if args.check_results_root and chk_blobs:
            merged = os.path.join(args.work, run.run_id, "poolcheck", "fused_chk")
            name = "check_" + "_".join(tag_of(b) for b in chk_blobs)
            if not all(os.path.exists(os.path.join(devkit, "eval_chk", f"summary_{sl}_all.json")) for sl in SLICES):
                shutil.rmtree(merged, ignore_errors=True)
                os.makedirs(merged)
                for c in configs:
                    out = {}
                    for b in chk_blobs:                     # keyframes in the order of the blobs, as the tables are joined
                        out.update(s3.read_results(os.path.join(args.check_results_root, folder_of(b), c + ".json")))
                    s3.write_results(os.path.join(merged, c + ".json"), out, *USES[c.split("-", 1)[1]])
                for mn in (0, 30):
                    s3.stream(run, [sys.executable, os.path.join(HERE, "evaluate.py"), "--dataroot", args.dataroot, "--results", merged,
                                    "--out", os.path.join(devkit, "eval_chk"), "--min-range", str(mn), "--gt-scenes-from-results"],
                              keep=lambda l: not l.startswith(("Accumulating", "Calculating", "Saving", "Rendering")))
                shutil.rmtree(merged, ignore_errors=True)
            population(name, chk_blobs, check="eval_chk")
        plan_path = os.path.join(run.summary, "plan.json")
        json.dump(dict(populations=pops), open(plan_path, "w"), indent=1)
        run.set("populations", {n: dict(blobs=w, keyframes=sum(next(iter(frames_of[b])) for b in w), scenes=sum(len(scenes_of[b]) for b in w))
                                for n, w in members.items()})

        # ---- the bootstrap. Saved replicates are reused only if the tables are the ones they were computed from.
        digest = hashlib.sha256(json.dumps(sorted((r["folder"], r["system"], r["range"], r["source_sha256"]) for r in inventory)).encode()).hexdigest()
        mark = os.path.join(run.raw, "replicates", "_tables.sha256")
        redo = not (os.path.exists(mark) and open(mark).read().strip() == digest)
        s3.stream(run, [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "boot", "--matches", match_dir, "--out", run.dir,
                        "--pilot", devkit, "--plan", plan_path, "--B", str(args.B), "--seed", str(args.seed),
                        "--workers", str(args.workers)] + (["--redo"] if redo else []))
        with open(mark, "w") as fh:
            fh.write(digest)
        check = os.path.join(run.summary, "check_against_devkit.csv")
        if os.path.exists(check):
            rows = list(csv.DictReader(open(check, newline="")))
            worst = max(float(r["abs_diff"]) for r in rows)
            frames_ok = all(r["frames_devkit"] == r["frames_this_run"] for r in rows)
            run.set("check_of_joined_tables_against_devkit", dict(blobs=chk_blobs, values=len(rows), largest_abs_diff=worst, frame_counts_equal=frames_ok))
            if worst > 1e-9 or not frames_ok:
                raise RuntimeError(f"joined match tables and the devkit on the merged files disagree: {worst:.2e}")
        equal = {n: ({("camgone/LF", "clean/CP")} if set(w) <= set(cam_gone_same) else set()) for n, w in members.items()}
        verdicts = two_part_table(os.path.join(run.summary, "comparisons.csv"), os.path.join(run.summary, "two_part_test.csv"), equal)
        run.set("late_fusion_without_cameras_identical_to_lidar_detector_blobs", cam_gone_same)
        est = {}
        for r in csv.DictReader(open(os.path.join(run.summary, "systems.csv"), newline="")):
            if r["range"] == "min0_max0" and r["metric"] in ("mAP", "NDS", "mAVE"):
                est.setdefault(r["population"], {}).setdefault(r["system"], {})[r["metric"]] = round(float(r["estimate"]), 4)
        run.set("full_range_estimates", est)
        for n in members:
            for k in ("clean/BF", "clean/BFL", "clean/CP", "clean/FCOS", "clean/LF"):
                if k in est.get(n, {}):
                    v = est[n][k]
                    run.log(f"{n}, full range, {k}: mAP {v['mAP']:.3f}  NDS {v['NDS']:.3f}  mAVE {v['mAVE']:.3f}")
        for r in verdicts:
            if r["range"] == "min0_max0" and r["metric"] == "mAP":
                run.log(f"{r['population']}, two-part test, part {r['part']}, {r['fused_system']} against {r['reference']}: mAP difference "
                        f"{float(r['diff']):+.4f} [{float(r['ci_low']):+.4f}, {float(r['ci_high']):+.4f}] -> {r['verdict']}")
        total = run.manifest["populations"]["val_all"]
        listed = " ".join("%02d" % b for b in blobs)
        run.finish(outputs_drive=run.dir,
                   notes=f"{total['keyframes']} keyframes in {total['scenes']} scenes of blobs {listed}, "
                         f"{len(configs)} systems, B = {args.B}; estimation")
    except BaseException as exc:
        import traceback
        run.log("FAILED: " + traceback.format_exc())
        run.finish(status="failed", notes=str(exc)[:300], outputs_drive=run.dir)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("passes")
    p.add_argument("--run-root", required=True)
    p.add_argument("--run-id", default=None)
    p.add_argument("--slug", default="allval-passes")
    p.add_argument("--notebook", default="colab/step3_all_validation.ipynb")
    p.add_argument("--dataroot", required=True)
    p.add_argument("--mmdet3d", default="/content/mmdetection3d")
    p.add_argument("--inputs", required=True, help="folder with the fused_blobNN.tar.xz archives (fused_b1b10.tar.xz for blob 10)")
    p.add_argument("--links", default=None, help="private JSON file with the download addresses; never logged")
    p.add_argument("--work", required=True)
    p.add_argument("--ckpt-bf", required=True)
    p.add_argument("--ckpt-bfl", required=True)
    p.add_argument("--ckpt-cp", required=True)
    p.add_argument("--checkpoint-addresses", default="{}")
    p.add_argument("--blobs", nargs="+", required=True)
    p.add_argument("--frames", type=int, default=0, help="first N validation keyframes of each blob (0 = all); a test of the code path")
    p.add_argument("--seed", type=int, default=20261206, help="seed of the few resamples of the per-blob check")
    p.add_argument("--infer-seed", type=int, default=0, help="seed of the detector passes (sweep choice, thinning), as on blob 01")
    p.add_argument("--audit-frames", type=int, default=20)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--only-passes", nargs="*", help="test: restrict the detector passes, e.g. BF:clean BFL:clean")
    q = sub.add_parser("pool")
    q.add_argument("--run-root", required=True)
    q.add_argument("--run-id", default=None)
    q.add_argument("--slug", default="allval-pooled")
    q.add_argument("--notebook", default="colab/step3_all_validation.ipynb")
    q.add_argument("--dataroot", required=True, help="nuScenes metadata; read only for the check of joined tables")
    q.add_argument("--work", required=True)
    q.add_argument("--sources", nargs="+", required=True, help="folders or zip archives of match tables, one or more per blob")
    q.add_argument("--check-results-root", default=None, help="results folder of a passes run on this machine, for the check of joined tables")
    q.add_argument("--check-blobs", nargs="*", default=[])
    q.add_argument("--B", type=int, default=2000)
    q.add_argument("--seed", type=int, default=20261206, help="bootstrap seed, as in Step 1 and on blob 01")
    q.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    q.add_argument("--allow-partial", action="store_true", help="test: accept blobs that are missing or cut short")
    args = ap.parse_args()
    {"passes": cmd_passes, "pool": cmd_pool}[args.cmd](args)


if __name__ == "__main__":
    main()
