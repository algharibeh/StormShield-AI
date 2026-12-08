"""Write the Colab notebooks of the recorded steps: colab/step1_bootstrap.ipynb, colab/step2_cost.ipynb,
colab/confirm_blob07.ipynb and colab/step3_bevfusion.ipynb.

The notebooks are thin: they prepare the runtime, fetch the inputs, call one script of this
repository at a stated commit, and store the run folder. Edit the cells here and run
  python scripts/build_step_notebooks.py
"""
import io
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def save(name, cells, gpu=False):
    meta = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}}
    if gpu:
        meta["accelerator"] = "GPU"
        meta["colab"]["gpuType"] = "T4"
    nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}
    path = os.path.join(ROOT, "colab", name)
    io.open(path, "w", encoding="utf-8", newline="\n").write(json.dumps(nb, indent=1) + "\n")
    print("wrote", path)


SETTINGS = '''
REPO_URL = "https://github.com/algharibeh/StormShield-AI.git"  #@param {type:"string"}
REPO_REF = "main"  #@param {type:"string"}
USE_DRIVE = True  #@param {type:"boolean"}
DRIVE_DIR = "/content/drive/MyDrive/StormShield-AI"  #@param {type:"string"}
LOCAL_LINK = False  #@param {type:"boolean"}
RUN_ID = ""  #@param {type:"string"}
DOWNLOAD = False  #@param {type:"boolean"}
# REPO_REF: branch, tag or commit of the scripts; the manifest records the commit actually used.
# USE_DRIVE: write the run folder to Google Drive as the run proceeds, if Drive has been connected
#   with the optional cell below (that needs a click by the account's owner).
# LOCAL_LINK: inputs come from, and the run folder is copied to, the computer that shows this page,
#   relayed by colab/local_link_relay.js running in the page (see scripts/local_link_server.py).
# RUN_ID: leave empty for a new run; paste a run identifier to resume that run.
# DOWNLOAD: also offer the archives as browser downloads.
'''

CLONE = '''
!rm -rf /content/StormShield-AI && git clone -q "$REPO_URL" /content/StormShield-AI && git -C /content/StormShield-AI checkout -q "$REPO_REF"
!git -C /content/StormShield-AI rev-parse HEAD
'''

DRIVE_CELL = '''
#@title Optional: connect Google Drive (needs a click by the account's owner)
# Run this cell only when someone is at the keyboard to approve the connection. Skipped, the run
# folder stays on this runtime, and with LOCAL_LINK it is copied to the local computer instead.
from google.colab import drive
drive.mount("/content/drive")
'''

STORAGE = '''
#@title Storage: the run folder, and the inputs from Drive or from the local computer
import json, os, shutil, sys
sys.path.insert(0, "/content/StormShield-AI/scripts")
INPUTS = "/content/inputs"
os.makedirs(INPUTS, exist_ok=True)
ON_DRIVE = USE_DRIVE and os.path.isdir("/content/drive/MyDrive")
if ON_DRIVE:
    RUNS = os.path.join(DRIVE_DIR, "runs")
    INPUTS_DRIVE = os.path.join(DRIVE_DIR, "inputs", "step1")
    os.makedirs(INPUTS_DRIVE, exist_ok=True)
    for n in sorted(os.listdir(INPUTS_DRIVE)):
        if not os.path.exists(os.path.join(INPUTS, n)):
            shutil.copyfile(os.path.join(INPUTS_DRIVE, n), os.path.join(INPUTS, n))
else:
    RUNS = "/content/runs"
os.makedirs(RUNS, exist_ok=True)
import colab_local_link as link
OUTBOX = "/content/outbox" if LOCAL_LINK else None
if LOCAL_LINK:
    link.wait_for_inputs(INPUTS)
    if ON_DRIVE:
        for n in sorted(os.listdir(INPUTS)):
            if not n.endswith(".part") and not os.path.exists(os.path.join(INPUTS_DRIVE, n)):
                shutil.copyfile(os.path.join(INPUTS, n), os.path.join(INPUTS_DRIVE, n))
# Download links for the licensed nuScenes files are read from a private file among the inputs;
# they are never printed and never written to the run folder.
_lp = os.path.join(INPUTS, "nuscenes_links.json")
LINKS = json.load(open(_lp)) if os.path.exists(_lp) else {}
for n in sorted(os.listdir(INPUTS)):
    if n != "nuscenes_links.json" and not n.startswith("_"):
        print(f"{os.path.getsize(os.path.join(INPUTS, n)) / 1e6:9.1f} MB  {n}")
print("links available for:", sorted(LINKS), "| run folders in", RUNS, "| Google Drive connected:", ON_DRIVE)
'''

ARCHIVE = '''
#@title Archive the run folder; copy the archives to Drive and to the local computer
!cd "$RUNS" && rm -f /content/{RID}_core.zip /content/{RID}_raw.zip && zip -qr /content/{RID}_core.zip {RID} -x "{RID}/raw/*" && zip -qr -0 /content/{RID}_raw.zip {RID}/raw
!ls -la /content/{RID}_core.zip /content/{RID}_raw.zip
ARCHIVES = [f"/content/{RID}_core.zip", f"/content/{RID}_raw.zip"]
if USE_DRIVE and os.path.isdir("/content/drive/MyDrive"):      # also when Drive was connected after the run started
    os.makedirs(os.path.join(DRIVE_DIR, "archives"), exist_ok=True)
    for a in ARCHIVES:
        shutil.copyfile(a, os.path.join(DRIVE_DIR, "archives", os.path.basename(a)))
    _dst = os.path.join(DRIVE_DIR, "runs", RID)
    if os.path.abspath(RUN_DIR) != os.path.abspath(_dst):
        shutil.copytree(RUN_DIR, _dst, dirs_exist_ok=True)
    print("archives and run folder are on Drive")
else:
    print("Google Drive is not connected: no copy there")
if LOCAL_LINK:
    link.publish(ARCHIVES, OUTBOX)
if DOWNLOAD:
    from google.colab import files
    for a in ARCHIVES:
        files.download(a)
'''

INPUT_NOTE = """
**Inputs.** The `fused*.tar.xz` archives of the fused result files and a private file with
the nuScenes download links (nuScenes data is obtained from nuscenes.org under its terms of
use and is not distributed with this repository). They are read from
`StormShield-AI/inputs/step1/` on Google Drive, or copied from the computer that shows this
page when `LOCAL_LINK` is on (`scripts/local_link_server.py`, `colab/local_link_relay.js`).

**Outputs.** A run folder `<run id>/` with the manifest, the log, the raw outputs and the
summary tables, written to `StormShield-AI/runs/` on Drive as the run proceeds (and, with
`LOCAL_LINK`, copied to the local computer every ten minutes), and two archives of it. An interrupted run is resumed by pasting its identifier into `RUN_ID`.
"""


def step1():
    save("step1_bootstrap.ipynb", [
        md("""
# Step 1: intervals and paired tests on the existing detection files

Part of the StormShield-AI project. No detector is run here. The fused result files that
already exist are matched to ground truth once with the nuScenes devkit, then validation
scenes are resampled with replacement and every metric is recomputed, paired across
systems. The output is, for each slice, an estimate with a 95 % interval for every system
and the difference between systems with an interval and a p-value.

**Runtime:** CPU is enough (Runtime > Change runtime type > CPU).
""" + INPUT_NOTE),
        code("#@title Settings" + SETTINGS + '''B = 5000  #@param {type:"integer"}
SEED = 20261206  #@param {type:"integer"}
'''),
        code('''
#@title Scripts at the chosen commit, and a Python 3.11 environment with the nuScenes devkit
%cd /content
!pip install -q uv
![ -x /content/venv/bin/python ] || uv venv --python 3.11 /content/venv -q
PY = "/content/venv/bin/python"
!uv pip install --python $PY -q "numpy<2" nuscenes-devkit
''' + CLONE + '''!MPLBACKEND=Agg $PY -c "import nuscenes, numpy; print('numpy', numpy.__version__)"
!nproc; free -g | head -2
'''),
        code(DRIVE_CELL),
        code(STORAGE + '''
_meta = os.path.join(INPUTS, "v1.0-trainval_meta.tgz")
if not os.path.exists(_meta):
    import subprocess
    subprocess.run(["wget", "-q", "-O", _meta + ".part", LINKS["meta"]], check=True)
    os.replace(_meta + ".part", _meta)
print(f"metadata archive: {os.path.getsize(_meta) / 1e6:.1f} MB")
'''),
        code('''
#@title Run: match once, then bootstrap over scenes (the log is also written to the run folder)
# With LOCAL_LINK on, new files of the run folder also leave for the local computer every ten minutes.
cmd = [PY, "/content/StormShield-AI/scripts/step1_run.py", "--run-root", RUNS, "--inputs", INPUTS, "--work", "/content/work",
       "--B", str(B), "--seed", str(SEED), "--workers", str(os.cpu_count())] + (["--run-id", RUN_ID] if RUN_ID else [])
assert link.run_and_bundle(cmd, RUNS, OUTBOX) == 0, "the run failed; see the log above"
'''),
        code('''
#@title The primary hypotheses and the check against the devkit summaries
import glob
import pandas as pd
RUN_DIR = os.path.join(RUNS, RUN_ID) if RUN_ID else sorted(glob.glob(os.path.join(RUNS, "*-step1-bootstrap-*")))[-1]
RID = os.path.basename(RUN_DIR)
man = json.load(open(os.path.join(RUN_DIR, "manifest.json")))
print(RID, man["status"], man.get("check_against_devkit"))
pd.read_csv(os.path.join(RUN_DIR, "summary", "primary_hypotheses.csv"))
'''),
        code(ARCHIVE),
    ])


def step2():
    save("step2_cost.ipynb", [
        md("""
# Step 2: cost of the late-fusion pipeline on one GPU

Part of the StormShield-AI project. The two public pretrained detectors (CenterPoint for
LiDAR, FCOS3D for the cameras) are timed on the validation keyframes of one nuScenes blob:
each alone, then both started together on the one GPU. The fusion step is timed on the CPU
from the detection files that already exist. Peak GPU memory and parameter counts are
recorded. Nothing is trained and no accuracy is computed.

**Runtime:** GPU (Runtime > Change runtime type > T4 GPU). The GPU model is written to the
manifest; a different GPU gives different numbers.

Order: install (10 min), data (10 to 20 min), infos (12 min), timing (about 20 min).
""" + INPUT_NOTE),
        code("#@title Settings" + SETTINGS + '''BLOB = 1  #@param {type:"integer"}
FRAMES = 300  #@param {type:"integer"}
PASSES = 3  #@param {type:"integer"}
DATA_ROOT = "/content/data/nuscenes"
VERSION = "v1.0-trainval"
import os; os.makedirs(DATA_ROOT, exist_ok=True)
'''),
        code('''
#@title Install MMDetection3D in a Python 3.11 environment (Colab's default Python is too new for these libraries)
%cd /content
!pip install -q uv
![ -x /content/venv/bin/python ] || uv venv --python 3.11 /content/venv -q
PY = "/content/venv/bin/python"
!uv pip install --python $PY -q "setuptools<70" wheel "numpy<2" torch==2.1.2 torchvision==0.16.2
!uv pip install --python $PY -q mmengine==0.10.4 mmdet==3.2.0 nuscenes-devkit openmim scikit-learn
!uv pip install --python $PY -q mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
![ -d /content/mmdetection3d ] || git clone -q -b v1.4.0 https://github.com/open-mmlab/mmdetection3d.git /content/mmdetection3d
%cd /content/mmdetection3d
!uv pip install --python $PY -q -e . --no-build-isolation
!$PY -c "import torch, mmcv, mmdet, mmdet3d; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mmcv', mmcv.__version__, 'mmdet3d', mmdet3d.__version__)"
''' + CLONE + '''!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
'''),
        code(DRIVE_CELL),
        code(STORAGE),
        code('''
#@title Get the data (streaming extract; camera sweep images are not used by either detector)
import subprocess
os.chdir(DATA_ROOT)
def stream_extract(url, exclude=""):
    # the link is passed through the environment so that it is not echoed in the output
    env = dict(os.environ, NUSC_URL=url)
    subprocess.run(f'wget -qO- "$NUSC_URL" | tar -xzf - {exclude}', shell=True, check=True, env=env)
if not os.path.isdir(os.path.join(DATA_ROOT, "v1.0-trainval")):
    stream_extract(LINKS["meta"])
if not os.path.isdir(os.path.join(DATA_ROOT, "samples", "LIDAR_TOP")):
    stream_extract(LINKS[f"blob{BLOB:02d}"], "--exclude='sweeps/CAM_*'")
print(sorted(os.listdir(DATA_ROOT)))
!df -h /content | tail -1
'''),
        code(r"""
#@title Build info files (only scenes whose files are present)
os.chdir("/content/mmdetection3d")
os.environ["PYTHONPATH"] = "/content/mmdetection3d"
os.makedirs("/content/mmdetection3d/data", exist_ok=True)
if not os.path.exists("/content/mmdetection3d/data/nuscenes"):
    os.symlink(DATA_ROOT, "/content/mmdetection3d/data/nuscenes")  # update_infos_to_v2 hardcodes ./data/nuscenes
script = r'''
import os, sys
sys.path.insert(0, "/content/mmdetection3d")
import mmengine
from tools.dataset_converters import nuscenes_converter as nc
from tools.dataset_converters.update_infos_to_v2 import update_pkl_infos
root, version, prefix = sys.argv[1], sys.argv[2], "nuscenes"
AVAIL = set()
def get_available_scenes(nusc):
    avail = []
    for scene in nusc.scene:
        sample = nusc.get("sample", scene["first_sample_token"])
        sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        if os.path.exists(os.path.join(nusc.dataroot, sd["filename"])):
            avail.append(scene); AVAIL.add(scene["token"])
    print("scenes with files on disk:", len(avail))
    return avail
nc.get_available_scenes = get_available_scenes
_orig_track = mmengine.track_iter_progress
def track_filtered(items, *a, **k):
    items = [s for s in items if not (isinstance(s, dict) and "scene_token" in s) or s["scene_token"] in AVAIL]
    return _orig_track(items, *a, **k)
mmengine.track_iter_progress = track_filtered
nc.create_nuscenes_infos(root, prefix, version=version, max_sweeps=10)
for split in ("train", "val"):
    pkl = os.path.join(root, f"{prefix}_infos_{split}.pkl")
    if len(mmengine.load(pkl)["infos"]) == 0:
        print("no", split, "keyframes in this blob: nothing to convert")
        continue
    update_pkl_infos("nuscenes", out_dir=root, pkl_path=pkl)
print("done")
'''
open("/content/make_infos.py", "w").write(script)
if not os.path.exists(os.path.join(DATA_ROOT, "nuscenes_infos_val.pkl")):
    !$PY /content/make_infos.py $DATA_ROOT $VERSION
!ls -la $DATA_ROOT/*.pkl
"""),
        code('''
#@title Download checkpoints (addresses read from the repository metafiles)
import glob, yaml
os.chdir("/content/mmdetection3d")
LIDAR_CFG = "centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d"
CAM_CFG = "fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_nus-mono3d_finetune"
def ckpt_url(cfg_name):
    meta = yaml.safe_load(open(f"configs/{cfg_name.split('_')[0]}/metafile.yml"))
    for m in meta["Models"]:
        if m["Config"].endswith(cfg_name + ".py"):
            return m["Weights"]
    raise KeyError(cfg_name)
os.makedirs("checkpoints", exist_ok=True)
ADDR = {}
for cfg in (LIDAR_CFG, CAM_CFG):
    url = ckpt_url(cfg); print(url)
    subprocess.run(["wget", "-q", "-nc", "-P", "checkpoints", url], check=True)
    ADDR[os.path.basename(url)] = url
LIDAR_CKPT = os.path.abspath(glob.glob("checkpoints/centerpoint*.pth")[0])
CAM_CKPT = os.path.abspath(glob.glob("checkpoints/fcos3d*.pth")[0])
json.dump(ADDR, open("/content/ckpt_addresses.json", "w"))
print(LIDAR_CKPT); print(CAM_CKPT)
'''),
        code('''
#@title Unpack the existing detections of this blob (for the fusion timing) and run the measurement
import tarfile
FUSED = "/content/fused"
FUSED_DIR = os.path.join(FUSED, "fused" if BLOB == 1 else f"fused_blob{BLOB:02d}")
if not os.path.isdir(FUSED_DIR):
    with tarfile.open(os.path.join(INPUTS, f"fused_blob{BLOB:02d}.tar.xz"), "r:xz") as tf:
        tf.extractall(FUSED)
os.environ["PYTHONPATH"] = "/content/mmdetection3d:/content/StormShield-AI/scripts"
addr = open("/content/ckpt_addresses.json").read()
os.chdir("/content/mmdetection3d")
cmd = [PY, "/content/StormShield-AI/scripts/step2_cost.py", "--run-root", RUNS, "--dataroot", DATA_ROOT,
       "--lidar-cfg", f"configs/centerpoint/{LIDAR_CFG}.py", "--lidar-ckpt", LIDAR_CKPT,
       "--cam-cfg", f"configs/fcos3d/{CAM_CFG}.py", "--cam-ckpt", CAM_CKPT, "--checkpoint-addresses", addr,
       "--fused", FUSED_DIR, "--blob", str(BLOB), "--frames", str(FRAMES), "--passes", str(PASSES)] + (["--run-id", RUN_ID] if RUN_ID else [])
assert link.run_and_bundle(cmd, RUNS, OUTBOX) == 0, "the run failed; see the log above"
'''),
        code('''
#@title The tables
import pandas as pd
from IPython.display import display
RUN_DIR = os.path.join(RUNS, RUN_ID) if RUN_ID else sorted(glob.glob(os.path.join(RUNS, "*-step2-cost-*")))[-1]
RID = os.path.basename(RUN_DIR)
man = json.load(open(os.path.join(RUN_DIR, "manifest.json")))
print(RID, man["status"], man.get("gpu"), man.get("checks"))
for name in ("latency_components.csv", "memory_and_parameters.csv", "latency_per_configuration.csv"):
    display(pd.read_csv(os.path.join(RUN_DIR, "summary", name)).round(2))
'''),
        code(ARCHIVE),
    ], gpu=True)


def confirm():
    save("confirm_blob07.ipynb", [
        md("""
# Confirmation of the far-range hypothesis on one untouched blob

Part of the StormShield-AI project. `docs/HYPOTHESES.md` declares, before this blob is
processed, that radar velocity lowers the velocity error of LiDAR + camera beyond 30 m. This
notebook processes the blob once: the two public pretrained detectors run on its keyframes,
the fusion uses the blend weight fixed at 0.1 with nothing fitted, the devkit scores the
result, and the scene bootstrap gives the 95 % interval that decides the hypothesis. The
blob's scenes belong to the training split of the detectors; that limit is stated with the
result.

**Runtime:** GPU (T4). Standard memory is enough: ground truth is loaded for this blob's scenes only.

Order: install (10 min), data (10 to 20 min), infos (12 min), LiDAR detector (20 min),
camera detector (about 2 h), fusion, devkit evaluation and bootstrap (about 40 min).
""" + INPUT_NOTE),
        code("#@title Settings" + SETTINGS + '''BLOB = 7  #@param {type:"integer"}
SPLIT = "train"  #@param {type:"string"}
BLEND_A = 0.1  #@param {type:"number"}
B = 2000  #@param {type:"integer"}
SEED = 20261206  #@param {type:"integer"}
DATA_ROOT = "/content/data/nuscenes"
VERSION = "v1.0-trainval"
OUT_DIR = "/content/out"
import os; os.makedirs(DATA_ROOT, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)
# BLEND_A, B and SEED are fixed by docs/HYPOTHESES.md and by the estimation run; do not change them.
'''),
        code('''
#@title Install MMDetection3D in a Python 3.11 environment (Colab's default Python is too new for these libraries)
%cd /content
!pip install -q uv
![ -x /content/venv/bin/python ] || uv venv --python 3.11 /content/venv -q
PY = "/content/venv/bin/python"
!uv pip install --python $PY -q "setuptools<70" wheel "numpy<2" torch==2.1.2 torchvision==0.16.2
!uv pip install --python $PY -q mmengine==0.10.4 mmdet==3.2.0 nuscenes-devkit openmim scikit-learn
!uv pip install --python $PY -q mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
![ -d /content/mmdetection3d ] || git clone -q -b v1.4.0 https://github.com/open-mmlab/mmdetection3d.git /content/mmdetection3d
%cd /content/mmdetection3d
!uv pip install --python $PY -q -e . --no-build-isolation
!$PY -c "import torch, mmcv, mmdet, mmdet3d; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mmcv', mmcv.__version__, 'mmdet3d', mmdet3d.__version__)"
''' + CLONE + '''!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
'''),
        code(DRIVE_CELL),
        code(STORAGE),
        code('''
#@title Get the data (streaming extract; camera sweep images are not used by either detector)
import subprocess
os.chdir(DATA_ROOT)
def stream_extract(url, exclude=""):
    # the link is passed through the environment so that it is not echoed in the output
    env = dict(os.environ, NUSC_URL=url)
    subprocess.run(f'wget -qO- "$NUSC_URL" | tar -xzf - {exclude}', shell=True, check=True, env=env)
if not os.path.isdir(os.path.join(DATA_ROOT, "v1.0-trainval")):
    stream_extract(LINKS["meta"])
if not os.path.isdir(os.path.join(DATA_ROOT, "samples", "LIDAR_TOP")):
    stream_extract(LINKS[f"blob{BLOB:02d}"], "--exclude='sweeps/CAM_*'")
print(sorted(os.listdir(DATA_ROOT)))
!df -h /content | tail -1
'''),
        code(r"""
#@title Build info files (only scenes whose files are present)
os.chdir("/content/mmdetection3d")
os.environ["PYTHONPATH"] = "/content/mmdetection3d"
os.makedirs("/content/mmdetection3d/data", exist_ok=True)
if not os.path.exists("/content/mmdetection3d/data/nuscenes"):
    os.symlink(DATA_ROOT, "/content/mmdetection3d/data/nuscenes")  # update_infos_to_v2 hardcodes ./data/nuscenes
script = r'''
import os, sys
sys.path.insert(0, "/content/mmdetection3d")
import mmengine
from tools.dataset_converters import nuscenes_converter as nc
from tools.dataset_converters.update_infos_to_v2 import update_pkl_infos
root, version, prefix = sys.argv[1], sys.argv[2], "nuscenes"
AVAIL = set()
def get_available_scenes(nusc):
    avail = []
    for scene in nusc.scene:
        sample = nusc.get("sample", scene["first_sample_token"])
        sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        if os.path.exists(os.path.join(nusc.dataroot, sd["filename"])):
            avail.append(scene); AVAIL.add(scene["token"])
    print("scenes with files on disk:", len(avail))
    return avail
nc.get_available_scenes = get_available_scenes
_orig_track = mmengine.track_iter_progress
def track_filtered(items, *a, **k):
    items = [s for s in items if not (isinstance(s, dict) and "scene_token" in s) or s["scene_token"] in AVAIL]
    return _orig_track(items, *a, **k)
mmengine.track_iter_progress = track_filtered
nc.create_nuscenes_infos(root, prefix, version=version, max_sweeps=10)
for split in ("train", "val"):
    pkl = os.path.join(root, f"{prefix}_infos_{split}.pkl")
    if len(mmengine.load(pkl)["infos"]) == 0:
        print("no", split, "keyframes in this blob: nothing to convert")
        continue
    update_pkl_infos("nuscenes", out_dir=root, pkl_path=pkl)
print("done")
'''
open("/content/make_infos.py", "w").write(script)
if not os.path.exists(os.path.join(DATA_ROOT, "nuscenes_infos_val.pkl")):
    !$PY /content/make_infos.py $DATA_ROOT $VERSION
!ls -la $DATA_ROOT/*.pkl
"""),
        code('''
#@title Download checkpoints (addresses read from the repository metafiles)
import glob, yaml
os.chdir("/content/mmdetection3d")
LIDAR_CFG = "centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d"
CAM_CFG = "fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_nus-mono3d_finetune"
def ckpt_url(cfg_name):
    meta = yaml.safe_load(open(f"configs/{cfg_name.split('_')[0]}/metafile.yml"))
    for m in meta["Models"]:
        if m["Config"].endswith(cfg_name + ".py"):
            return m["Weights"]
    raise KeyError(cfg_name)
os.makedirs("checkpoints", exist_ok=True)
ADDR = {}
for cfg in (LIDAR_CFG, CAM_CFG):
    url = ckpt_url(cfg); print(url)
    subprocess.run(["wget", "-q", "-nc", "-P", "checkpoints", url], check=True)
    ADDR[os.path.basename(url)] = url
LIDAR_CKPT = os.path.abspath(glob.glob("checkpoints/centerpoint*.pth")[0])
CAM_CKPT = os.path.abspath(glob.glob("checkpoints/fcos3d*.pth")[0])
json.dump(ADDR, open("/content/ckpt_addresses.json", "w"))
print(LIDAR_CKPT); print(CAM_CKPT)
'''),
        code(r"""
#@title Run both detectors on the keyframes of this blob, write nuScenes-format JSON
import gzip
os.chdir("/content/mmdetection3d")
os.environ["PYTHONPATH"] = "/content/mmdetection3d:/content"
prep = r'''
import os, sys
from mmengine.config import Config
cfg_name, split, data_root, out_dir = sys.argv[1:5]
cfg = Config.fromfile(f"configs/{cfg_name.split('_')[0]}/{cfg_name}.py")
ann = f"nuscenes_infos_{split}.pkl"
cfg.test_dataloader.dataset.ann_file = ann
cfg.test_dataloader.dataset.data_root = data_root
cfg.test_evaluator.ann_file = os.path.join(data_root, ann)
cfg.test_evaluator.data_root = data_root
cfg.test_evaluator.format_only = True
tag = f"{cfg_name.split('_')[0]}_{split}"
cfg.test_evaluator.jsonfile_prefix = os.path.join(out_dir, tag)
path = f"/content/{tag}.py"; cfg.dump(path)
print(path); print(tag)
'''
open("/content/prepare_cfg.py", "w").write(prep)

def keep(path):
    # a finished detection file leaves the runtime at once: gzipped, to Drive and to the local computer
    gz = os.path.join("/content/keep", os.path.basename(path) + ".gz")
    os.makedirs("/content/keep", exist_ok=True)
    with open(path, "rb") as fi, gzip.open(gz + ".tmp", "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo, 1 << 22)
    os.replace(gz + ".tmp", gz)
    if USE_DRIVE and os.path.isdir("/content/drive/MyDrive"):
        os.makedirs(os.path.join(DRIVE_DIR, "detections"), exist_ok=True)
        shutil.copyfile(gz, os.path.join(DRIVE_DIR, "detections", os.path.basename(gz)))
    if LOCAL_LINK:
        link.publish([gz], OUTBOX)

DETS = {}
for cfg_name, ckpt in ((LIDAR_CFG, LIDAR_CKPT), (CAM_CFG, CAM_CKPT)):
    out = subprocess.run([PY, "/content/prepare_cfg.py", cfg_name, SPLIT, DATA_ROOT, OUT_DIR], capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stderr); raise SystemExit("config preparation failed")
    cfg_path, tag = out.stdout.strip().splitlines()[-2:]
    final = os.path.join(OUT_DIR, f"{tag}_blob{BLOB:02d}.json")
    DETS[cfg_name.split("_")[0]] = final
    restored = os.path.join(INPUTS, os.path.basename(final) + ".gz")      # a finished file brought back for a resumed session
    if not os.path.exists(final) and os.path.exists(restored):
        with gzip.open(restored, "rb") as fi, open(final, "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 22)
    if os.path.exists(final):
        print("=== already done, skipping", tag); continue
    print("=== running", tag)
    !$PY tools/test.py $cfg_path $ckpt --work-dir /content/work/$tag
    found = glob.glob(os.path.join(OUT_DIR, tag, "**", "results_nusc.json"), recursive=True)
    print("results:", found)
    if not found:
        raise SystemExit(f"no result file for {tag}")
    shutil.copy(found[0], final)
    keep(final)
print(DETS)
"""),
        code('''
#@title Fuse with the fixed weight, score with the devkit, bootstrap over scenes: the confirmation run
os.environ["PYTHONPATH"] = "/content/mmdetection3d:/content/StormShield-AI/scripts"
addr = open("/content/ckpt_addresses.json").read()
cmd = [PY, "/content/StormShield-AI/scripts/confirm_run.py", "--run-root", RUNS, "--dataroot", DATA_ROOT,
       "--lidar", DETS["centerpoint"], "--camera", DETS["fcos3d"], "--work", "/content/work_confirm",
       "--blob", str(BLOB), "--split", SPLIT, "--blend-a", str(BLEND_A), "--B", str(B), "--seed", str(SEED),
       "--workers", str(os.cpu_count()), "--checkpoints", LIDAR_CKPT, CAM_CKPT, "--checkpoint-addresses", addr] + (["--run-id", RUN_ID] if RUN_ID else [])
assert link.run_and_bundle(cmd, RUNS, OUTBOX) == 0, "the run failed; see the log above"
'''),
        code('''
#@title The result
import pandas as pd
from IPython.display import display
RUN_DIR = os.path.join(RUNS, RUN_ID) if RUN_ID else sorted(glob.glob(os.path.join(RUNS, "*-step1-confirm-*")))[-1]
RID = os.path.basename(RUN_DIR)
man = json.load(open(os.path.join(RUN_DIR, "manifest.json")))
print(RID, man["status"], man.get("confirmation"), man.get("check_against_devkit"))
display(pd.read_csv(os.path.join(RUN_DIR, "summary", "primary_hypotheses.csv")))
'''),
        code(ARCHIVE),
    ], gpu=True)


INSTALL_MM3D = """
#@title Install MMDetection3D in a Python 3.11 environment (Colab's default Python is too new for these libraries)
%cd /content
!pip install -q uv
![ -x /content/venv/bin/python ] || uv venv --python 3.11 /content/venv -q
PY = "/content/venv/bin/python"
!uv pip install --python $PY -q "setuptools<70" wheel "numpy<2" torch==2.1.2 torchvision==0.16.2
!uv pip install --python $PY -q mmengine==0.10.4 mmdet==3.2.0 nuscenes-devkit openmim scikit-learn
!uv pip install --python $PY -q mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
!uv pip install --python $PY -q spconv-cu120   # the BEVFusion checkpoints store sparse-convolution weights in the spconv 2 layout
![ -d /content/mmdetection3d ] || git clone -q -b v1.4.0 https://github.com/open-mmlab/mmdetection3d.git /content/mmdetection3d
%cd /content/mmdetection3d
!uv pip install --python $PY -q -e . --no-build-isolation
!$PY -c "import torch, mmcv, mmdet, mmdet3d, spconv; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mmcv', mmcv.__version__, 'mmdet3d', mmdet3d.__version__, 'spconv', spconv.__version__)"
"""

GET_DATA = """
#@title Get the data (streaming extract; camera sweep images are not used by any detector here)
import subprocess
os.chdir(DATA_ROOT)
def stream_extract(url, exclude=""):
    # the link is passed through the environment so that it is not echoed in the output
    env = dict(os.environ, NUSC_URL=url)
    subprocess.run(f'wget -qO- "$NUSC_URL" | tar -xzf - {exclude}', shell=True, check=True, env=env)
if not os.path.isdir(os.path.join(DATA_ROOT, "v1.0-trainval")):
    stream_extract(LINKS["meta"])
if not os.path.isdir(os.path.join(DATA_ROOT, "samples", "LIDAR_TOP")):
    stream_extract(LINKS[f"blob{BLOB:02d}"], "--exclude='sweeps/CAM_*'")
print(sorted(os.listdir(DATA_ROOT)))
!df -h /content | tail -1
"""

BUILD_INFOS = r"""
#@title Build info files (only scenes whose files are present)
os.chdir("/content/mmdetection3d")
os.environ["PYTHONPATH"] = "/content/mmdetection3d"
os.makedirs("/content/mmdetection3d/data", exist_ok=True)
if not os.path.exists("/content/mmdetection3d/data/nuscenes"):
    os.symlink(DATA_ROOT, "/content/mmdetection3d/data/nuscenes")  # update_infos_to_v2 hardcodes ./data/nuscenes
script = r'''
import os, sys
sys.path.insert(0, "/content/mmdetection3d")
import mmengine
from tools.dataset_converters import nuscenes_converter as nc
from tools.dataset_converters.update_infos_to_v2 import update_pkl_infos
root, version, prefix = sys.argv[1], sys.argv[2], "nuscenes"
AVAIL = set()
def get_available_scenes(nusc):
    avail = []
    for scene in nusc.scene:
        sample = nusc.get("sample", scene["first_sample_token"])
        sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        if os.path.exists(os.path.join(nusc.dataroot, sd["filename"])):
            avail.append(scene); AVAIL.add(scene["token"])
    print("scenes with files on disk:", len(avail))
    return avail
nc.get_available_scenes = get_available_scenes
_orig_track = mmengine.track_iter_progress
def track_filtered(items, *a, **k):
    items = [s for s in items if not (isinstance(s, dict) and "scene_token" in s) or s["scene_token"] in AVAIL]
    return _orig_track(items, *a, **k)
mmengine.track_iter_progress = track_filtered
nc.create_nuscenes_infos(root, prefix, version=version, max_sweeps=10)
for split in ("train", "val"):
    pkl = os.path.join(root, f"{prefix}_infos_{split}.pkl")
    if len(mmengine.load(pkl)["infos"]) == 0:
        print("no", split, "keyframes in this blob: nothing to convert")
        continue
    update_pkl_infos("nuscenes", out_dir=root, pkl_path=pkl)
print("done")
'''
open("/content/make_infos.py", "w").write(script)
if not os.path.exists(os.path.join(DATA_ROOT, "nuscenes_infos_val.pkl")):
    !$PY /content/make_infos.py $DATA_ROOT $VERSION
!ls -la $DATA_ROOT/*.pkl
"""


def step3():
    save("step3_bevfusion.ipynb", [
        md("""
# Step 3: a feature-level camera + LiDAR detector under the same sensor failures as the late fusion

Part of the StormShield-AI project. BEVFusion (camera + LiDAR, public pretrained checkpoint,
nothing trained) runs on the validation keyframes of one nuScenes blob with all sensors and
under five sensor failures: cameras removed, LiDAR removed, LiDAR on a single sweep, and
LiDAR thinned in two ways. The late fusion of the earlier measurements (CenterPoint boxes
merged with FCOS3D boxes) is read from its existing result files and scored beside it:
official devkit, scene bootstrap, and a two-part test of each fusion against the single
sensors. `docs/STEP3_PLAN.md` states the definitions and the verdict rules. These keyframes
have been evaluated before, so every result is an estimate, not a confirmation.

**Runtime:** GPU (T4). Standard memory is enough.

**Smoke test first.** Set `FRAMES = 120`, `B = 50`, `TIME_FRAMES = 30`, `SLUG = "bevfusion-smoke"`:
every pass and every scoring stage runs on a few keyframes (about 25 min after the data is in
place). Then `FRAMES = 0`, `B = 2000`, `TIME_FRAMES = 300`, `SLUG = "bevfusion-failures"` for the run.

Order: install (10 min), data (10 to 20 min), infos (12 min), checkpoints, the run. The run builds
BEVFusion's two compiled operations first (about 5 min), with a CUDA compiler of the version PyTorch was built for.
""" + INPUT_NOTE),
        code("#@title Settings" + SETTINGS + """BLOB = 1  #@param {type:"integer"}
FRAMES = 0  #@param {type:"integer"}
B = 2000  #@param {type:"integer"}
SEED = 20261206  #@param {type:"integer"}
INFER_SEED = 0  #@param {type:"integer"}
TIME_FRAMES = 300  #@param {type:"integer"}
SLUG = "bevfusion-failures"  #@param {type:"string"}
DATA_ROOT = "/content/data/nuscenes"
VERSION = "v1.0-trainval"
import os; os.makedirs(DATA_ROOT, exist_ok=True)
# FRAMES: 0 = every validation keyframe of the blob; a number = the first keyframes only (smoke test).
# B and SEED: resamples of scenes and the seed rule, as in Step 1. INFER_SEED: seed of the detector passes.
"""),
        code(INSTALL_MM3D + CLONE + """!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"""),
        code(DRIVE_CELL),
        code(STORAGE),
        code(GET_DATA),
        code(BUILD_INFOS),
        code(r"""
#@title Download checkpoints (addresses read from the MMDetection3D repository itself)
import glob, re, yaml
os.chdir("/content/mmdetection3d")
readme = open("projects/BEVFusion/README.md").read()
urls = sorted(set(re.findall(r"https://download\.openmmlab\.com/[^)\s]+\.pth", readme)))
BF_URL = [u for u in urls if "/bevfusion_lidar-cam_" in u][0]
BFL_URL = [u for u in urls if "/bevfusion_lidar_voxel" in u][0]
CP_CFG = "centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d"
meta = yaml.safe_load(open("configs/centerpoint/metafile.yml"))
CP_URL = [m["Weights"] for m in meta["Models"] if m["Config"].endswith(CP_CFG + ".py")][0]
os.makedirs("checkpoints", exist_ok=True)
ADDR = {}
for url in (BF_URL, BFL_URL, CP_URL):
    print(url)
    subprocess.run(["wget", "-q", "-nc", "-P", "checkpoints", url], check=True)
    ADDR[os.path.basename(url)] = url
BF_CKPT, BFL_CKPT, CP_CKPT = (os.path.abspath(os.path.join("checkpoints", os.path.basename(u))) for u in (BF_URL, BFL_URL, CP_URL))
json.dump(ADDR, open("/content/ckpt_addresses.json", "w"))
!ls -la checkpoints
"""),
        code("""
#@title Run: build the operations, every detector pass, devkit, bootstrap, two-part test, timing
# With LOCAL_LINK on, new files of the run folder also leave for the local computer every ten minutes.
os.environ["PYTHONPATH"] = "/content/mmdetection3d:/content/StormShield-AI/scripts"
os.chdir("/content/mmdetection3d")
addr = open("/content/ckpt_addresses.json").read()
cmd = [PY, "/content/StormShield-AI/scripts/step3_run.py", "--run-root", RUNS, "--dataroot", DATA_ROOT, "--inputs", INPUTS,
       "--work", "/content/work_step3", "--ckpt-bf", BF_CKPT, "--ckpt-bfl", BFL_CKPT, "--ckpt-cp", CP_CKPT,
       "--checkpoint-addresses", addr, "--blob", str(BLOB), "--frames", str(FRAMES), "--B", str(B), "--seed", str(SEED),
       "--infer-seed", str(INFER_SEED), "--time-frames", str(TIME_FRAMES), "--slug", SLUG,
       "--workers", str(os.cpu_count())] + (["--run-id", RUN_ID] if RUN_ID else [])
assert link.run_and_bundle(cmd, RUNS, OUTBOX) == 0, "the run failed; see the log above"
"""),
        code("""
#@title The tables
import pandas as pd
from IPython.display import display
RUN_DIR = os.path.join(RUNS, RUN_ID) if RUN_ID else max(glob.glob(os.path.join(RUNS, "*-step3-*")), key=os.path.getmtime)
RID = os.path.basename(RUN_DIR)
man = json.load(open(os.path.join(RUN_DIR, "manifest.json")))
print(RID, man["status"], man.get("check_against_devkit"), man.get("assembly"))
display(pd.DataFrame(man.get("devkit_full_range", {})).T)
for name in ("condition_audit.csv", "detector_passes.csv", "two_part_test.csv", "latency_bevfusion.csv"):
    path = os.path.join(RUN_DIR, "summary", name)
    if os.path.exists(path):
        display(pd.read_csv(path).round(4))
"""),
        code(ARCHIVE),
    ], gpu=True)


if __name__ == "__main__":
    step1()
    step2()
    confirm()
    step3()
