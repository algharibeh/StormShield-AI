"""Build the all-in-Colab notebook: detectors, radar fusion and evaluation in one session.

The notebook is generated from two sources so that neither is edited by hand twice:
  * colab/nuscenes_inference.ipynb  the install / data / info / checkpoint / inference cells
  * scripts/*.py                    the fusion and evaluation code, embedded as one bundle

Every finished output is copied to Google Drive as soon as it exists, and a new
session first restores what Drive already holds, so an interrupted session
resumes instead of starting again.

Usage:
  python scripts/build_colab_notebook.py                      # colab/nuscenes_pipeline.ipynb, link placeholders
  python scripts/build_colab_notebook.py --meta-url URL --blob-url URL --out colab/private/x.ipynb
"""
import argparse
import base64
import copy
import hashlib
import io
import json
import os
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE = ["common.py", "fuse.py", "evaluate.py", "blend_by_distance.py", "slice_metrics.py"]

INTRO = """# nuScenes radar late fusion, complete run in Colab

One session per nuScenes blob: the two public pretrained detectors (CenterPoint for LiDAR,
FCOS3D for the cameras), then radar association, late fusion and the official devkit
evaluation. No model is trained.

**Before running:** Runtime > Change runtime type > GPU (T4). In the settings cell, paste the
download links for the metadata and one blob, obtained from nuscenes.org while logged in
(the links are tied to your account and must not be shared).

**Getting the outputs off the Colab machine.** With `DOWNLOAD_RESULTS` on, the browser downloads
`detections_<blob>.zip` as soon as the detectors finish and `results_<blob>.zip` at the end.
Optionally, `SAVE_TO_DRIVE` also copies every finished output to `DRIVE_DIR/<blob tag>/` on Google
Drive as soon as it exists; a new session then restores those files first and skips the work they
represent, so an interrupted run resumes instead of starting again.

Order: install (10 min), data (10 min), infos (12 min), LiDAR inference (20 min), camera
inference (2.5 h), fusion (25 min), evaluation (about 1 h).
"""

SETTINGS_EXTRA = """RUN_FUSION = True  #@param {type:"boolean"}  radar association, late fusion and devkit evaluation after the detectors
DOWNLOAD_RESULTS = True  #@param {type:"boolean"}  browser download of the detections when the detectors finish, and of the results at the end
SAVE_TO_DRIVE = False  #@param {type:"boolean"}  optional: also copy every finished output to Google Drive, so an interrupted session can resume
DRIVE_DIR = "/content/drive/MyDrive/StormShield-AI"  #@param {type:"string"}  Drive folder used when SAVE_TO_DRIVE is on (about 0.5 GB per blob)
"""

STORAGE = r'''#@title Persistent storage: restore finished outputs from Drive, save each new one as soon as it exists
import gzip, os, re, shutil
m = re.search(r"trainval(\d+)_blobs", BLOB_TGZ)
BLOB_TAG = "mini" if USE_MINI else (f"blob{m.group(1)}" if m else "blob")
STORE = None
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    STORE = os.path.join(DRIVE_DIR, BLOB_TAG)
    os.makedirs(STORE, exist_ok=True)

def keep(path):
    """Copy one finished output to Drive. Large JSON is stored gzipped; the copy is written under a
    temporary name and renamed, so a session that dies mid-copy never leaves a half file behind."""
    if STORE is None or not os.path.isfile(path):
        return
    dst = os.path.join(STORE, os.path.relpath(path, OUT_DIR))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if path.endswith(".json") and os.path.getsize(path) > 5e6:
        dst += ".gz"
        with open(path, "rb") as fi, gzip.open(dst + ".part", "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo, 1 << 22)
    else:
        shutil.copyfile(path, dst + ".part")
    os.replace(dst + ".part", dst)
    print(f"saved to Drive: {os.path.relpath(dst, DRIVE_DIR)}  {os.path.getsize(dst) / 1e6:.1f} MB")

restored = []
if STORE:
    for root, _, names in os.walk(STORE):
        for name in names:
            if name.endswith(".part"):
                continue
            src = os.path.join(root, name)
            dst = os.path.join(OUT_DIR, os.path.relpath(src, STORE))
            if name.endswith(".json.gz"):
                dst = dst[:-3]
            if os.path.exists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if name.endswith(".json.gz"):
                with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 22)
            else:
                shutil.copyfile(src, dst)
            restored.append(os.path.relpath(dst, OUT_DIR))
print("blob tag:", BLOB_TAG)
print("restored from Drive:", sorted(restored) if restored else "nothing (fresh run)")
'''

MERGE = r'''#@title Merge train+val per detector
import json, os
def merge(prefix, suffix=""):
    out = {"meta": None, "results": {}}
    for split in ("val", "train"):
        p = os.path.join(OUT_DIR, f"{prefix}_{split}{suffix}.json")
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}: the inference cell has not finished this part")
        d = json.load(open(p)); out["meta"] = d["meta"]; out["results"].update(d["results"])
    dst = os.path.join(OUT_DIR, f"{prefix}{suffix}.json"); json.dump(out, open(dst, "w"))
    print(dst, len(out["results"]), "samples")
for tag in RUN_TAGS:
    merge("centerpoint", ("_" + tag) if tag else "")
if not SKIP_CAMERA:
    merge("fcos3d")
# The detectors are the long part of the session, so their output leaves the machine now,
# before the fusion steps start.
dets = os.path.join(OUT_DIR, f"detections_{BLOB_TAG}.zip")
!cd $OUT_DIR && rm -f $dets && zip -q -j $dets centerpoint*.json fcos3d*.json && ls -la $dets
if DOWNLOAD_RESULTS:
    from google.colab import files
    files.download(dets)
'''

RADAR_PACK = r'''#@title Pack the radar keyframes (small; a later fusion-only session can use them instead of the whole blob)
import glob, os, subprocess
pack = os.path.join(OUT_DIR, f"radar_keyframes_{BLOB_TAG}.tgz")
if os.path.exists(pack):
    print("already packed:", pack)
else:
    dirs = sorted(os.path.relpath(d, DATA_ROOT) for d in glob.glob(os.path.join(DATA_ROOT, "samples", "RADAR_*")))
    subprocess.run(["tar", "-czf", pack + ".part", "-C", DATA_ROOT] + dirs, check=True)
    os.replace(pack + ".part", pack)
    print(pack, f"{os.path.getsize(pack) / 1e6:.0f} MB,", sum(len(os.listdir(os.path.join(DATA_ROOT, d))) for d in dirs), "files")
    keep(pack)
'''

SCRIPTS = r'''#@title Write the fusion and evaluation scripts (the embedded copy of scripts/ from the repository)
import base64, hashlib, io, os, tarfile
SCRIPTS_B64 = """
@@BUNDLE@@
"""
raw = base64.b64decode(SCRIPTS_B64)
print("scripts bundle sha256:", hashlib.sha256(raw).hexdigest()[:16], "(expected @@SHA@@)")
os.makedirs("/content/project", exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
    tf.extractall("/content/project")
print(sorted(os.listdir("/content/project/scripts")))
!uv pip install --python $PY -q scikit-learn matplotlib pyquaternion
!$PY -c "import sklearn, numpy, nuscenes; print('sklearn', sklearn.__version__, 'numpy', numpy.__version__)"
'''

FUSION = r'''#@title Radar association and late fusion (weights fitted on this blob's training scenes)
import glob, os, subprocess
RES = os.path.join(OUT_DIR, "results"); os.makedirs(RES, exist_ok=True)
FUSED = os.path.join(RES, f"fused_{BLOB_TAG}")
FUSED_LA = os.path.join(RES, f"fused_{BLOB_TAG}_la")

def step(cmd, log):
    """Run one script from the project folder, show the end of its log, stop the notebook if it failed."""
    print(">>", " ".join(cmd[1:]))
    with open(log, "a") as fh:
        code = subprocess.run(cmd, cwd="/content/project", stdout=fh, stderr=subprocess.STDOUT).returncode
    print(open(log).read()[-1800:])
    keep(log)
    if code != 0:
        raise SystemExit(f"step failed with exit code {code}; full log in {log}")

if RUN_FUSION:
    lidar, camera = os.path.join(OUT_DIR, "centerpoint.json"), os.path.join(OUT_DIR, "fcos3d.json")
    if os.path.exists(os.path.join(FUSED, "L+C+R.json")):      # the last file fuse.py writes
        print("fusion already done:", FUSED)
    else:
        step([PY, "scripts/fuse.py", "--dataroot", DATA_ROOT, "--version", VERSION, "--lidar", lidar, "--camera", camera,
              "--out", FUSED, "--fit-on", "cv"], os.path.join(RES, f"run_fuse_{BLOB_TAG}.log"))
        for f in sorted(glob.glob(os.path.join(FUSED, "*.json"))):
            keep(f)
    blended, summary = os.path.join(FUSED_LA, "L+C+Ra.json"), os.path.join(RES, f"blend_by_distance_{BLOB_TAG}.json")
    if os.path.exists(blended) and os.path.exists(summary):
        print("distance-aware blend already done:", blended)
    else:
        os.makedirs(FUSED_LA, exist_ok=True)
        step([PY, "scripts/blend_by_distance.py", "--dataroot", DATA_ROOT, "--version", VERSION, "--lidar", lidar,
              "--camera", camera, "--base", os.path.join(FUSED, "L+C.json"), "--out", blended, "--summary", summary],
             os.path.join(RES, f"run_blend_{BLOB_TAG}.log"))
        keep(blended); keep(summary)
'''

EVALUATION = r'''#@title Official devkit evaluation: full range and beyond 30 m, plus rain / night slices when this blob has them
import json, os
def slice_list():
    """Slices that exist in this blob's validation scenes, read from the scene descriptions."""
    meta = os.path.join(DATA_ROOT, VERSION)
    scene_of = {s["token"]: s["scene_token"] for s in json.load(open(os.path.join(meta, "sample.json")))}
    desc = {s["token"]: s["description"].lower() for s in json.load(open(os.path.join(meta, "scene.json")))}
    val_scenes = {scene_of[t] for t in json.load(open(os.path.join(OUT_DIR, "centerpoint_val.json")))["results"]}
    out = [None]
    for kw in ("rain", "night"):
        hits = [kw in desc[s] for s in val_scenes]
        print(f"validation scenes: {len(hits)}, with '{kw}': {sum(hits)}")
        if any(hits):
            out.append(kw)
            if not all(hits):
                out.append("not-" + kw)
    return out

if RUN_FUSION:
    for keyword in slice_list():
        for min_range in (0, 30):
            tag = f"min{min_range}_max0_{keyword or 'all'}"
            extra = (["--scene-keyword", keyword] if keyword else []) + (["--min-range", str(min_range)] if min_range else [])
            for folder, name in ((FUSED, f"eval_{BLOB_TAG}"), (FUSED_LA, f"eval_{BLOB_TAG}_la")):
                out_dir = os.path.join(RES, name)
                summary = os.path.join(out_dir, f"summary_{tag}.json")
                if not os.path.exists(summary):
                    step([PY, "scripts/evaluate.py", "--dataroot", DATA_ROOT, "--version", VERSION, "--results", folder,
                          "--out", out_dir] + extra, os.path.join(RES, f"run_eval_{BLOB_TAG}.log"))
                    keep(summary)
                present = os.path.join(out_dir, f"present_{tag}.json")
                if keyword and not os.path.exists(present):
                    # the devkit pads a class that is absent from a slice; this re-averages over the classes present
                    step([PY, "scripts/slice_metrics.py", "--summary", summary, "--dataroot", DATA_ROOT, "--scene-keyword", keyword,
                          "--frames", os.path.join(OUT_DIR, "centerpoint_val.json"), "--out", present] + (["--min-range", str(min_range)] if min_range else []),
                         os.path.join(RES, f"run_eval_{BLOB_TAG}.log"))
                    keep(present)
'''

PACKAGE = r'''#@title Result tables, and the archives for download
import glob, json, os, zipfile
if RUN_FUSION:
    for tag in ("min0_max0_all", "min30_max0_all"):
        rows = json.load(open(os.path.join(RES, f"eval_{BLOB_TAG}", f"summary_{tag}.json")))
        rows.update(json.load(open(os.path.join(RES, f"eval_{BLOB_TAG}_la", f"summary_{tag}.json"))))
        print(f"\n{BLOB_TAG}  {tag}")
        print("{:8} {:>7} {:>7} {:>7} {:>7} {:>7}".format("config", "frames", "NDS", "mAP", "mATE", "mAVE"))
        for name in ("C", "C+Rv", "L", "L+Rv", "L+C", "L+C+Rv", "L+C+Ra", "L+C+R"):
            r = rows[name]
            print("{:8} {:7d} {:7.3f} {:7.3f} {:7.3f} {:7.3f}".format(name, r["samples"], r["NDS"], r["mAP"], r["mATE"], r["mAVE"]))
# One archive with everything the fusion steps produced: the summaries and logs, the fused result
# files (so any slice can be re-evaluated later without fusing again) and the radar keyframes.
tables = os.path.join(OUT_DIR, f"results_{BLOB_TAG}.zip")
with zipfile.ZipFile(tables, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for f in sorted(glob.glob(os.path.join(OUT_DIR, "results", "**", "*"), recursive=True)):
        name = os.path.basename(f)
        wanted = name.startswith(("summary_", "present_", "blend_by_distance_", "run_")) or os.path.basename(os.path.dirname(f)).startswith("fused_")
        if os.path.isfile(f) and wanted:
            z.write(f, os.path.relpath(f, OUT_DIR))
    pack = os.path.join(OUT_DIR, f"radar_keyframes_{BLOB_TAG}.tgz")
    if os.path.exists(pack):
        z.write(pack, os.path.basename(pack), compress_type=zipfile.ZIP_STORED)
print(tables, f"{os.path.getsize(tables) / 1e6:.0f} MB")
if DOWNLOAD_RESULTS:
    from google.colab import files
    files.download(tables)
print("outputs of this session:", OUT_DIR, "| Drive copy:", STORE if STORE else "off")
'''

OUTRO = """`detections_<blob>.zip` holds the detections of both detectors. `results_<blob>.zip` holds the
evaluation summaries, the logs, the fused result files and the radar keyframes of this blob. With
`SAVE_TO_DRIVE` on, the same outputs are also in the Drive folder.

For the degradation rows, set `SKIP_CAMERA = True` and either `LIDAR_KEEP_RATIO = 0.25` or a `LIDAR_RUNS`
list such as `[{"tag": "sw1", "sweeps": 1}, {"tag": "sw1_far", "sweeps": 1, "range_keep": "1.0,0.5,0.2,0.1"}]`,
with `RUN_FUSION = False`; the fusion cells here cover the clean run.
"""


def src_of(cell):
    s = cell["source"]
    return s if isinstance(s, str) else "".join(s)


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def bundle_scripts():
    """Deterministic tar.gz of the scripts (fixed order, times and owners), base64 in 100-column lines."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name in BUNDLE:
            data = open(os.path.join(ROOT, "scripts", name), "rb").read().replace(b"\r\n", b"\n")
            info = tarfile.TarInfo("scripts/" + name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tf.addfile(info, io.BytesIO(data))
    import gzip
    raw = gzip.compress(buf.getvalue(), 9, mtime=0)
    b64 = base64.b64encode(raw).decode()
    return "\n".join(b64[i:i + 100] for i in range(0, len(b64), 100)), hashlib.sha256(raw).hexdigest()[:16]


def build(meta_url, blob_url):
    base = json.load(open(os.path.join(ROOT, "colab", "nuscenes_inference.ipynb"), encoding="utf-8"))
    by_title = {}
    for c in base["cells"]:
        if c["cell_type"] == "code":
            by_title[src_of(c).splitlines()[0]] = c

    def take(prefix):
        hits = [c for t, c in by_title.items() if t.startswith(prefix)]
        assert len(hits) == 1, (prefix, len(hits))
        return copy.deepcopy(hits[0])

    settings = src_of(take("#@title Settings"))
    anchor = 'OUT_DIR = "/content/out"'
    assert settings.count(anchor) == 1
    settings = settings.replace(anchor, SETTINGS_EXTRA + anchor)
    if meta_url:
        settings = settings.replace("PASTE_YOUR_NUSCENES_LINK_FOR_v1.0-trainval_meta.tgz", meta_url)
    if blob_url:
        settings = settings.replace("PASTE_YOUR_NUSCENES_LINK_FOR_v1.0-trainvalNN_blobs.tgz", blob_url)

    inference = src_of(take("#@title Run inference"))
    old = '            shutil.copy(found[0], os.path.join(OUT_DIR, f"{tag}.json"))\n'
    assert inference.count(old) == 1
    inference = inference.replace(old, old + '            keep(os.path.join(OUT_DIR, f"{tag}.json"))\n')
    assert "already done, skipping" in inference, "the skip guard is what makes a restored session resume"

    b64, sha = bundle_scripts()
    cells = [
        markdown(INTRO), code(settings), code(STORAGE),
        take("#@title Install"), take("#@title Get the data"), take("#@title Build info files"),
        take("#@title Download checkpoints"), code(inference), code(MERGE), code(RADAR_PACK),
        code(SCRIPTS.replace("@@BUNDLE@@", b64).replace("@@SHA@@", sha)),
        code(FUSION), code(EVALUATION), code(PACKAGE), markdown(OUTRO),
    ]
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    return {"cells": cells, "metadata": base["metadata"], "nbformat": base["nbformat"],
            "nbformat_minor": base["nbformat_minor"]}, sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-url", default=None, help="metadata link to prefill (private copies only)")
    ap.add_argument("--blob-url", default=None, help="blob link to prefill (private copies only)")
    ap.add_argument("--out", default=os.path.join("colab", "nuscenes_pipeline.ipynb"))
    args = ap.parse_args()
    nb, sha = build(args.meta_url, args.blob_url)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(f"wrote {out}: {len(nb['cells'])} cells, scripts bundle {sha}")


if __name__ == "__main__":
    main()
