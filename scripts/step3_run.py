"""Step 3 as one recorded run: a feature-level camera + LiDAR detector under the same sensor failures
as the late fusion, scored beside it.

BEVFusion (camera + LiDAR, public checkpoint, nothing trained) runs on the validation keyframes of
one nuScenes blob with all sensors and under each failure of step3_failures.py. The late fusion of
the earlier measurements (CenterPoint boxes merged with FCOS3D boxes) is taken from the result files
that already exist; where a failure has no such file it is produced here with the same merge rule.
docs/STEP3_PLAN.md states the definitions, the systems, the comparisons and the verdict rules.

As one recorded run (run_registry.py) this script
  1. builds BEVFusion's compiled operations if they are not importable, and records the build;
  2. audits what each failure does to the inputs (point counts, image values) on a few keyframes;
  3. runs every (detector, condition) pass and keeps the detection files;
  4. assembles one results folder: the new files and the late-fusion files, on the same keyframes;
  5. scores every file with the official devkit, at full range and beyond 30 m;
  6. repeats the devkit's matching and bootstraps over scenes (bootstrap_ci.py, plan from a file),
     paired across systems, and checks its point estimates against step 5;
  7. writes the two-part test table: with all sensors, does the fusion beat each single sensor;
     with one sensor gone, is it no worse than the remaining sensor alone;
  8. times the model step of BEVFusion as step2_cost.py timed the late fusion's detectors.

A run on a few keyframes with few resamples (--frames 120 --B 50) is the smoke test of the whole
chain. An interrupted run is resumed with --run-id: finished passes are kept.

Usage (the notebook colab/step3_bevfusion.ipynb calls exactly this, from the MMDetection3D root):
  python scripts/step3_run.py --run-root RUNS --dataroot DATA --inputs INPUTS --work /content/work_step3 \
      --ckpt-bf bevfusion_lidar-cam.pth --ckpt-bfl bevfusion_lidar.pth --ckpt-cp centerpoint.pth
"""
import argparse
import csv
import glob
import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile

os.environ["MPLBACKEND"] = "Agg"   # no display here; Colab's inline backend is unknown to this environment

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from run_registry import Run, sha256  # noqa: E402
import bootstrap_ci  # noqa: E402
from step3_failures import CONDITIONS  # noqa: E402

FOLDER = "fused_s3"       # bootstrap_ci.py matches folders whose name starts with "fused"
CFG = {
    "BF": "projects/BEVFusion/configs/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py",
    "BFL": "projects/BEVFusion/configs/bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py",
    "CP": "configs/centerpoint/centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py",
}
SYSTEMS = {
    "BF": "BEVFusion, camera + LiDAR (feature-level fusion, public checkpoint)",
    "BFz": "BEVFusion, camera + LiDAR, with the camera bird's-eye-view map set to zero",
    "BFL": "BEVFusion's LiDAR-only model (public checkpoint)",
    "CP": "CenterPoint, LiDAR only (the late fusion's LiDAR detector)",
    "FCOS": "FCOS3D, cameras only (the late fusion's camera detector)",
    "LF": "late fusion: CenterPoint boxes merged with FCOS3D boxes (LiDAR-primary merge)",
    "LFRv": "late fusion with radar velocity blended into the boxes",
}
# detector passes of this run: (model, condition) -> (group, system name in the results folder)
PASSES = [
    ("BF", "clean", "clean", "BF"), ("BFL", "clean", "clean", "BFL"),
    ("BF", "cam_black", "camgone", "BF"), ("BF", "cam_featzero", "camgone", "BFz"),
    ("BF", "lidar_none", "lidargone", "BF"),
    ("BF", "sw1", "sw1", "BF"), ("BFL", "sw1", "sw1", "BFL"),
    ("BF", "thin_pilot", "thinpilot", "BF"), ("BFL", "thin_pilot", "thinpilot", "BFL"),
    ("BF", "thin25", "thin25", "BF"), ("BFL", "thin25", "thin25", "BFL"), ("CP", "thin25", "thin25", "CP"),
]
# late-fusion files that already exist: (group, system) -> (archive, member)
EXISTING = {
    ("clean", "LF"): ("fused_blob01.tar.xz", "fused/L+C.json"), ("clean", "LFRv"): ("fused_blob01.tar.xz", "fused/L+C+Rv.json"),
    ("clean", "CP"): ("fused_blob01.tar.xz", "fused/L.json"), ("clean", "FCOS"): ("fused_blob01.tar.xz", "fused/C.json"),
    ("sw1", "LF"): ("fused_sw1.tar.xz", "fused_sw1/L+C.json"), ("sw1", "LFRv"): ("fused_sw1.tar.xz", "fused_sw1/L+C+Rv.json"),
    ("sw1", "CP"): ("fused_sw1.tar.xz", "fused_sw1/L.json"),
    ("thinpilot", "LF"): ("fused_keep25.tar.xz", "fused_keep25/L+C.json"),
    ("thinpilot", "LFRv"): ("fused_keep25.tar.xz", "fused_keep25/L+C+Rv.json"),
    ("thinpilot", "CP"): ("fused_keep25.tar.xz", "fused_keep25/L.json"),
}
GROUPS = {
    "clean": "all sensors working",
    "camgone": "cameras removed",
    "lidargone": "LiDAR removed",
    "sw1": "LiDAR on a single sweep",
    "thinpilot": "LiDAR thinned as in the earlier measurement (a random 25 to 100 % of the points per keyframe)",
    "thin25": "LiDAR thinned to exactly 25 % of the points",
}
FAILURES = [g for g in GROUPS if g != "clean"]
PUBLISHED = {"BF": dict(mAP=0.686, NDS=0.714), "BFL": dict(mAP=0.649, NDS=0.696)}   # project page, full validation split


def stream(run, args, cwd=None, env=None, keep=None):
    run.log("$ " + " ".join(args))
    proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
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


def read_results(path):
    with open(path) as fh:
        return json.load(fh)["results"]


def write_results(path, results, use_camera, use_lidar):
    meta = dict(use_camera=use_camera, use_lidar=use_lidar, use_radar=False, use_map=False, use_external=False)
    with open(path + ".part", "w") as fh:
        json.dump({"meta": meta, "results": results}, fh)
    os.replace(path + ".part", path)


def late_merge(lidar, camera, tokens):
    """The late fusion's merge of one keyframe's LiDAR and camera boxes, with the rule and the function
    of fuse.py (LiDAR boxes kept; a camera box kept where no same-class LiDAR box lies within 2.5 m and
    no kept camera box of its class within 1 m), raw scores, at most 500 boxes."""
    import fuse
    out = {}
    for t in tokens:
        boxes = [dict(b, _modality="lidar") for b in lidar.get(t, [])] + [dict(b, _modality="camera") for b in camera.get(t, [])]
        boxes.sort(key=lambda b: -b["detection_score"])
        out[t] = [fuse.clean(b) for b in fuse.nms_center(boxes, mode="lidar-primary")[:fuse.MAX_BOXES]]
    return out


def same_boxes(a, b):
    key = lambda x: (x["detection_name"], round(x["detection_score"], 9), tuple(round(v, 6) for v in x["translation"]),
                     tuple(round(v, 6) for v in x["velocity"]))
    return sorted(map(key, a)) == sorted(map(key, b))


def cuda_toolkit_for_torch(run):
    """A CUDA compiler of the major version PyTorch was built with. The extension builder of PyTorch refuses
    another major version, and a library built with it would load a second CUDA runtime. Looks under
    /usr/local; if none is there, installs the compiler and the runtime's development files from the
    distribution's CUDA repository, beside the toolkit already present. Returns (CUDA_HOME, description)."""
    q = subprocess.run([sys.executable, "-c", "import torch; print(torch.version.cuda)"], capture_output=True, text=True)
    want = q.stdout.strip()
    if q.returncode != 0 or "." not in want:
        return None, "PyTorch reports no CUDA version"
    major, minor = (int(x) for x in want.split(".")[:2])

    def found():
        homes = []
        for home in glob.glob(f"/usr/local/cuda-{major}.*"):
            if os.path.exists(os.path.join(home, "bin", "nvcc")) and os.path.exists(os.path.join(home, "include", "cuda_runtime.h")):
                homes.append((int(home.rsplit(".", 1)[-1]), home))
        homes.sort(key=lambda h: (h[0] < minor, abs(h[0] - minor)))      # the nearest minor version at or above PyTorch's
        return homes[0][1] if homes else None

    home, installed = found(), []
    if home is None:
        out = subprocess.run(["apt-cache", "search", "--names-only", f"^cuda-nvcc-{major}-[0-9]+$"], capture_output=True, text=True).stdout
        minors = sorted(int(line.split()[0].rsplit("-", 1)[-1]) for line in out.splitlines() if line.strip())
        pick = [m for m in minors if m >= minor][:1] or minors[-1:]
        if not pick:
            return None, f"no CUDA {major} compiler under /usr/local and none in the package repository"
        installed = [f"cuda-nvcc-{major}-{pick[0]}", f"cuda-cudart-dev-{major}-{pick[0]}"]
        run.log("installing " + " ".join(installed) + " (PyTorch was built with CUDA " + want + ")")
        r = subprocess.run(["apt-get", "install", "-y", "-qq"] + installed, capture_output=True, text=True)
        if r.returncode != 0:
            return None, "apt-get failed: " + (r.stderr or r.stdout).strip()[-300:]
        home = found()
        if home is None:
            return None, "the CUDA compiler was installed but is not under /usr/local"
    version = subprocess.run([os.path.join(home, "bin", "nvcc"), "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return home, dict(cuda_home=home, nvcc=version, torch_cuda=want, packages_installed=installed)


def host_compiler(run, newest=12, prefer=11):
    """The C++ compiler nvcc hands the CUDA sources to. PyTorch 2.1's headers do not compile under nvcc with
    GCC 13 (an error in ATen/core/boxing/impl/boxing.h); with GCC 11 the same sources build. Returns the path of g++-11 when the default compiler is newer than GCC 12
    (installing it if absent), or None to keep the default."""
    out = subprocess.run(["g++", "-dumpversion"], capture_output=True, text=True).stdout.strip()
    major = int(out.split(".")[0]) if out[:1].isdigit() else 0
    if major <= newest:
        return None
    path = shutil.which(f"g++-{prefer}")
    if path is None:
        run.log(f"installing g++-{prefer} (the default compiler is GCC {out})")
        subprocess.run(["apt-get", "install", "-y", "-qq", f"g++-{prefer}"], capture_output=True, text=True)
        path = shutil.which(f"g++-{prefer}")
    if path is None:
        run.log(f"g++-{prefer} could not be installed; building with GCC {out}")
    return path


def ensure_ops(run, mmdet3d, env):
    """BEVFusion's two compiled operations (bird's-eye-view pooling and its voxeliser)."""
    test = [sys.executable, "-c", "import projects.BEVFusion.bevfusion as m; print('BEVFusion operations import:', m.__name__)"]
    ok = subprocess.run(test, cwd=mmdet3d, env=env, capture_output=True, text=True).returncode == 0
    built, toolkit = False, None
    if not ok:
        home, toolkit = cuda_toolkit_for_torch(run)
        benv = dict(env)
        if home:
            import site
            # headers of the CUDA libraries PyTorch itself uses (cuBLAS, cuSPARSE, cuSOLVER), from its own wheels
            wheels = sorted(p for sp in site.getsitepackages() for p in glob.glob(os.path.join(sp, "nvidia", "*", "include")))
            benv.update(CUDA_HOME=home, CPATH=os.pathsep.join(wheels + [benv["CPATH"]] if benv.get("CPATH") else wheels),
                        PATH=os.path.join(home, "bin") + os.pathsep + benv.get("PATH", ""))
        run.log(f"CUDA toolkit for the build: {toolkit}")
        host = host_compiler(run)
        if host:
            benv.update(CC=host.replace("g++", "gcc"), CXX=host, NVCC_PREPEND_FLAGS="-ccbin " + host)
        if isinstance(toolkit, dict):
            toolkit["host_compiler"] = subprocess.run([host or "g++", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[:1]
        quiet = lambda line: any(w in line.lower() for w in ("error", "building", "copying", "finished", "installed"))
        try:
            stream(run, [sys.executable, "projects/BEVFusion/setup.py", "develop"], cwd=mmdet3d, env=benv, keep=quiet)
        except RuntimeError as exc:
            run.log(f"'setup.py develop' failed ({exc}); building the extensions in place instead")
            stream(run, [sys.executable, "projects/BEVFusion/setup.py", "build_ext", "--inplace"], cwd=mmdet3d, env=benv, keep=quiet)
        built = True
        chk = subprocess.run(test, cwd=mmdet3d, env=env, capture_output=True, text=True)
        if chk.returncode != 0:
            raise RuntimeError("BEVFusion's operations do not import after the build: " + chk.stderr.strip()[-600:])
    # The public BEVFusion checkpoints store their sparse-convolution weights in the layout of spconv 2
    # (out, D, H, W, in). Without that library MMDetection3D falls back to MMCV's sparse convolution, whose
    # layout is (D, H, W, in, out): square kernels then load without complaint in the wrong orientation and
    # the LiDAR branch returns noise.
    probe = ("import spconv, cumm; from mmdet3d.models.layers.spconv import IS_SPCONV2_AVAILABLE as ok; "
             "print('SPCONV', spconv.__version__, cumm.__version__, ok)")
    sp = subprocess.run([sys.executable, "-c", probe], cwd=mmdet3d, env=env, capture_output=True, text=True)
    line = [l for l in sp.stdout.splitlines() if l.startswith("SPCONV ")]
    if sp.returncode != 0 or not line or not line[0].endswith("True"):
        raise RuntimeError("spconv 2 is not installed or not registered; the BEVFusion checkpoints need it "
                           "(pip install spconv-cu120): " + (sp.stderr.strip()[-300:] or sp.stdout.strip()[-300:]))
    _, sp_version, cumm_version, _ = line[0].split()
    run.set("sparse_convolution", dict(library="spconv", version=sp_version, cumm=cumm_version, registered_in_mmdet3d=True))
    run.log(f"sparse convolution: spconv {sp_version} (cumm {cumm_version}), registered in MMDetection3D")
    libs = sorted(glob.glob(os.path.join(mmdet3d, "projects", "BEVFusion", "bevfusion", "ops", "*", "*.so")))
    run.set("bevfusion_operations", dict(built_in_this_run=built, command="python projects/BEVFusion/setup.py develop", toolkit=toolkit,
                                         libraries=[dict(name=os.path.basename(p), bytes=os.path.getsize(p), sha256=sha256(p)) for p in libs]))
    run.log(f"BEVFusion operations import; built in this run: {built}; libraries: {[os.path.basename(p) for p in libs]}")


def plan_comparisons(have):
    comps = []

    def pair(a, b, group):
        if a in have and b in have:
            comps.append(dict(kind="pair", a=a, b=b, group=group))

    # part 1: with all sensors, the fusion against each single sensor
    pair("clean/LF", "clean/CP", "part1")
    pair("clean/LF", "clean/FCOS", "part1")
    pair("clean/BF", "clean/BFL", "part1")
    pair("clean/BF", "clean/FCOS", "part1")
    pair("clean/BF", "clean/CP", "part1-other-family")
    # part 2: with one sensor gone, the fusion against the remaining sensor alone
    pair("camgone/LF", "clean/CP", "part2")
    pair("lidargone/LF", "clean/FCOS", "part2")
    pair("camgone/BF", "clean/BFL", "part2")
    pair("camgone/BFz", "clean/BFL", "part2")
    pair("lidargone/BF", "clean/FCOS", "part2")
    pair("camgone/BF", "clean/CP", "part2-other-family")
    pair("camgone/BFz", "clean/CP", "part2-other-family")
    # a degraded LiDAR: the fusion against each sensor alone under the same degradation
    for g in ("sw1", "thinpilot", "thin25"):
        pair(f"{g}/LF", f"{g}/CP", "degraded")
        pair(f"{g}/LF", "clean/FCOS", "degraded")
        pair(f"{g}/BF", f"{g}/BFL", "degraded")
        pair(f"{g}/BF", "clean/FCOS", "degraded")
        pair(f"{g}/BF", f"{g}/CP", "degraded-other-family")
    # what each failure costs each system
    for g in FAILURES:
        for s in ("LF", "LFRv", "BF", "BFL", "CP"):
            pair(f"{g}/{s}", f"clean/{s}", "cost-of-failure")
    pair("camgone/BFz", "clean/BF", "cost-of-failure")
    # the two fusions against each other, and which loses more
    for g in GROUPS:
        pair(f"{g}/BF", f"{g}/LF", "feature-level-minus-late")
        pair(f"{g}/BF", f"{g}/LFRv", "feature-level-minus-late")
        pair(f"{g}/LFRv", f"{g}/LF", "radar-velocity")
    pair("camgone/BFz", "camgone/LF", "feature-level-minus-late")
    for g in FAILURES:
        for s in ("BF", "BFz"):
            need = [f"{g}/{s}", "clean/BF", f"{g}/LF", "clean/LF"]
            if all(n in have for n in need):
                comps.append(dict(kind="did", a=need[0], b=need[1], c=need[2], d=need[3], group="loss-difference"))
    return comps


def two_part_table(run_dir, constructed_equal):
    """The verdicts, read from comparisons.csv. Rule of docs/STEP3_PLAN.md: part 1 is met against a single
    sensor when the 95 % interval of (fusion minus that sensor) lies above zero; part 2 is failed when the
    interval of (fusion with a sensor gone minus the remaining sensor alone) lies below zero."""
    rows = []
    for r in csv.DictReader(open(os.path.join(run_dir, "summary", "comparisons.csv"), newline="")):
        # full range: the devkit's mAP and NDS (all ten classes are present on this blob); beyond 30 m some
        # classes have no ground truth, so only the mAP over the classes present is read there
        wanted = ("mAP", "NDS") if r["range"] == "min0_max0" else ("mAP_present",)
        if not r["group"].startswith(("part1", "part2")) or r["metric"] not in wanted or r["kind"] != "pair":
            continue
        a, b = r["comparison"].split(" minus ")
        lo, hi = float(r["ci_low"]), float(r["ci_high"])
        part = 1 if r["group"].startswith("part1") else 2
        if (a, b) in constructed_equal:
            verdict = "equal by construction"
        elif part == 1:
            verdict = "beats it" if lo > 0 else ("worse" if hi < 0 else "no difference shown")
        else:
            verdict = "worse" if hi < 0 else ("better" if lo > 0 else "no loss shown")
        family = "late fusion" if a.split("/")[1].startswith("LF") else "BEVFusion"
        rows.append(dict(fusion=family, part=part, fused_system=a, reference=b,
                         reference_family="same family" if (family == "late fusion") == (b.split("/")[1] in ("CP", "FCOS")) else "other family",
                         range=r["range"], metric=r["metric"], scenes=r["scenes"], frames=r["frames"],
                         fused=r["with_change"], reference_value=r["base"], diff=r["diff"], ci_low=r["ci_low"], ci_high=r["ci_high"],
                         p=r["p"], few_scenes=r["few_scenes"], verdict=verdict))
    rows.sort(key=lambda x: (x["range"], x["fusion"], x["part"], x["fused_system"], x["reference"], x["metric"]))
    if rows:
        with open(os.path.join(run_dir, "summary", "two_part_test.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--slug", default="bevfusion-failures")
    ap.add_argument("--notebook", default="colab/step3_bevfusion.ipynb")
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--mmdet3d", default="/content/mmdetection3d")
    ap.add_argument("--inputs", required=True, help="folder with fused_blob01.tar.xz, fused_keep25.tar.xz and fused_sw1.tar.xz")
    ap.add_argument("--work", required=True)
    ap.add_argument("--ckpt-bf", required=True)
    ap.add_argument("--ckpt-bfl", required=True)
    ap.add_argument("--ckpt-cp", required=True)
    ap.add_argument("--checkpoint-addresses", default="{}")
    ap.add_argument("--blob", type=int, default=1)
    ap.add_argument("--frames", type=int, default=0, help="first N validation keyframes of the blob (0 = all)")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261206, help="bootstrap seed, as in Step 1")
    ap.add_argument("--infer-seed", type=int, default=0, help="seed of the detector passes (sweep choice, thinning)")
    ap.add_argument("--audit-frames", type=int, default=20)
    ap.add_argument("--time-frames", type=int, default=300)
    ap.add_argument("--time-passes", type=int, default=3)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--only-passes", nargs="*", help="test: restrict the detector passes, e.g. BF:clean BFL:clean")
    args = ap.parse_args()
    if args.blob != 1:
        raise SystemExit("the late-fusion files under LiDAR degradation exist for blob 01 only")

    ckpt = {"BF": args.ckpt_bf, "BFL": args.ckpt_bfl, "CP": args.ckpt_cp}
    passes = [p for p in PASSES if not args.only_passes or f"{p[0]}:{p[1]}" in args.only_passes]
    settings = dict(frames=args.frames or "all", split="val", eval_config="detection_cvpr_2019",
                    conditions={c: CONDITIONS[c]["text"] for c in sorted({p[1] for p in passes})},
                    systems=SYSTEMS, groups=GROUPS, passes=[f"{m}:{c}" for m, c, _, _ in passes],
                    late_fusion_files={f"{g}/{s}": f"{a}:{m}" for (g, s), (a, m) in EXISTING.items()},
                    late_fusion_merge="LiDAR-primary, fuse.nms_center, raw scores, at most 500 boxes per keyframe",
                    B=args.B, resampling_unit="scene", interval="95 % percentile", test="two-sided paired bootstrap, centred",
                    exploratory_adjustment="Benjamini-Hochberg", primary_hypotheses="none: every comparison is estimation",
                    range_slices=[bootstrap_ci.slice_tag(*s) for s in bootstrap_ci.DEFAULT_SLICES],
                    two_part_rule="part 1 met when the interval of (fusion minus single sensor) lies above zero; "
                                  "part 2 failed when the interval of (fusion with a sensor gone minus the remaining sensor) lies below zero",
                    timing=dict(frames=args.time_frames, passes=args.time_passes, warmup=20,
                                timed="model.test_step between two torch.cuda.synchronize calls, fp32"),
                    published_full_validation=PUBLISHED, plan="docs/STEP3_PLAN.md")
    run = Run(args.run_root, step=3, slug=args.slug, gap="Gap 1; D5b",
              description="BEVFusion (camera + LiDAR, public checkpoint, inference only) on the validation keyframes of one blob with all "
                          "sensors and under five sensor failures, scored beside the late fusion with the devkit and a scene bootstrap; "
                          "two-part test of fusion against single sensors. Estimation on frames evaluated before.",
              notebook=args.notebook, repo_dir=REPO, settings=settings,
              seeds={"bootstrap": args.seed, "detector_passes": args.infer_seed}, blobs=[args.blob], run_id=args.run_id)
    try:
        mm = args.mmdet3d
        env = dict(os.environ, PYTHONPATH=f"{mm}{os.pathsep}{HERE}", MPLBACKEND="Agg")
        run.add_input(os.path.basename(REPO) + "/docs/STEP3_PLAN.md", os.path.join(REPO, "docs", "STEP3_PLAN.md"),
                      note="definitions, systems, comparisons and verdict rules, committed before the run")
        addresses = json.loads(args.checkpoint_addresses)
        for path in ckpt.values():
            run.add_checkpoint(os.path.basename(path), path, addresses.get(os.path.basename(path)))
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        run.log(f"GPU: {gpu or 'none'}; mode: {args.frames or 'all'} keyframes, B = {args.B}")

        ensure_ops(run, mm, env)

        # ---- the late-fusion files that already exist
        pilot = os.path.join(args.work, "pilot")
        work = os.path.join(args.work, run.run_id)      # detection files of one run are never reused by another
        os.makedirs(pilot, exist_ok=True)
        for arch in sorted({a for a, _ in EXISTING.values()}):
            src = os.path.join(args.inputs, arch)
            run.add_input(arch, src, note="result files of the earlier late-fusion measurements")
            marker = os.path.join(pilot, "." + arch + ".done")
            if not os.path.exists(marker):
                want = {m for a, m in EXISTING.values() if a == arch}
                with tarfile.open(src, "r:xz") as tf:
                    tf.extractall(pilot, members=[m for m in tf.getmembers() if m.name in want])
                open(marker, "w").close()

        # ---- what each failure does to the inputs
        det_dir = os.path.join(work, "det")
        raw_det = os.path.join(run.raw, "detections")
        audit_dir = os.path.join(run.raw, "audit")
        for d in (det_dir, raw_det, audit_dir):
            os.makedirs(d, exist_ok=True)
        base = [sys.executable, os.path.join(HERE, "step3_infer.py")]
        audit_rows = []
        for model, cond in sorted({(m, c) for m, c, _, _ in passes if c != "clean" and m != "BFL"}):
            out = os.path.join(audit_dir, f"{model}_{cond}.csv")
            if not os.path.exists(out):
                stream(run, base + ["audit", "--cfg", CFG[model], "--condition", cond, "--dataroot", args.dataroot, "--out", out,
                                    "--frames", str(args.audit_frames), "--seed", str(args.infer_seed)],
                       cwd=mm, env=env, keep=lambda l: l.startswith("STEP3_AUDIT"))
            rows = list(csv.DictReader(open(out, newline="")))
            kept = [float(r["points_kept_fraction"]) for r in rows]
            imax = [float(r[f"image_max_{cond}"]) for r in rows if r.get(f"image_max_{cond}") not in (None, "")]
            audit_rows.append(dict(model=model, condition=cond, definition=CONDITIONS[cond]["text"], keyframes=len(rows),
                                   points_kept_min=min(kept), points_kept_mean=sum(kept) / len(kept), points_kept_max=max(kept),
                                   points_clean_mean=sum(float(r["points_clean"]) for r in rows) / len(rows),
                                   image_max_under_failure=max(imax) if imax else ""))
        if audit_rows:
            with open(os.path.join(run.summary, "condition_audit.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(audit_rows[0].keys()))
                w.writeheader()
                w.writerows(audit_rows)

        # ---- the detector passes
        pass_rows = []
        for model, cond, group, name in passes:
            out = os.path.join(det_dir, f"{model}_{cond}.json")
            gz = os.path.join(raw_det, f"{model}_{cond}.json.gz")
            info_path = os.path.join(raw_det, f"{model}_{cond}.info.json")
            if not os.path.exists(out) and os.path.exists(gz):         # a resumed run on a new machine
                with gzip.open(gz, "rb") as fi, open(out + ".part", "wb") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 22)
                os.replace(out + ".part", out)
            if not os.path.exists(out):
                stream(run, base + ["infer", "--cfg", CFG[model], "--ckpt", ckpt[model], "--condition", cond, "--dataroot", args.dataroot,
                                    "--out", out, "--work-dir", os.path.join(work, "mm", f"{model}_{cond}"),
                                    "--frames", str(args.frames), "--seed", str(args.infer_seed), "--workers", str(min(args.workers, 4))],
                       cwd=mm, env=env,
                       keep=lambda l: l.startswith("STEP3_INFER") or any(w in l for w in ("Error", "error", "unexpected key", "missing keys",
                                                                                         "size mismatch", "do not match exactly")))
                shutil.copyfile(os.path.splitext(out)[0] + ".info.json", info_path)
                with open(out, "rb") as fi, gzip.open(gz + ".part", "wb", compresslevel=6) as fo:
                    shutil.copyfileobj(fi, fo, 1 << 22)
                os.replace(gz + ".part", gz)
            info = json.load(open(info_path))
            pass_rows.append(dict(model=model, condition=cond, group=group, system=name, keyframes=info["keyframes"],
                                  test_loop_seconds=info["test_loop_seconds"], seconds_per_keyframe=info["seconds_per_keyframe"],
                                  model_type=info["model_type"], pipeline=" > ".join(info["pipeline"]),
                                  bytes=os.path.getsize(out), sha256=sha256(out)))
            run.log(f"pass {model}:{cond}: {info['keyframes']} keyframes, {info['seconds_per_keyframe']} s per keyframe")
        with open(os.path.join(run.summary, "detector_passes.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pass_rows[0].keys()))
            w.writeheader()
            w.writerows(pass_rows)

        # ---- one results folder, every file on the same keyframes (one file in memory at a time)
        results = os.path.join(work, "results")
        folder = os.path.join(results, FOLDER)
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        source = {(g, n): (os.path.join(det_dir, f"{m}_{c}.json"), "detector pass of this run") for m, c, g, n in passes}
        source.update({k: (os.path.join(pilot, member), "existing late-fusion file") for k, (_, member) in EXISTING.items()})
        first = ("clean", "BF") if ("clean", "BF") in source else next(k for k, v in source.items() if v[1].startswith("detector"))
        ref_tokens = set(read_results(source[first][0]))
        late_tokens = set(read_results(source[("clean", "LF")][0]))
        tokens = sorted(ref_tokens & late_tokens)
        counts = dict(detector_keyframes=len(ref_tokens), late_fusion_keyframes=len(late_tokens), common=len(tokens))
        run.log(f"keyframes: {counts}")
        if not tokens or (not args.frames and ref_tokens != late_tokens):
            raise RuntimeError(f"the detector passes and the late-fusion files do not cover the same keyframes: {counts}")
        uses = {"BF": (True, True), "BFz": (True, True), "BFL": (False, True), "CP": (False, True), "FCOS": (True, False),
                "LF": (True, True), "LFRv": (True, True)}
        files = {}

        def put(g, n, r, origin):
            missing = len(set(tokens) - set(r))
            if missing:
                raise RuntimeError(f"{g}/{n} lacks {missing} of the common keyframes")
            path = os.path.join(folder, f"{g}-{n}.json")
            write_results(path, {t: r[t] for t in tokens}, *uses[n])
            files[f"{g}/{n}"] = dict(file=os.path.basename(path), bytes=os.path.getsize(path), sha256=sha256(path),
                                     boxes=sum(len(r[t]) for t in tokens), source=origin)

        for (g, n), (path, origin) in sorted(source.items()):
            put(g, n, read_results(path), origin)
        merged = "merged in this run with the late fusion's rule"
        lidar_clean = read_results(source[("clean", "CP")][0])
        camera = read_results(source[("clean", "FCOS")][0])
        existing = read_results(source[("clean", "LF")][0])
        again = late_merge(lidar_clean, camera, tokens)      # the merge function reproduces the late-fusion file that exists
        same = sum(same_boxes(again[t], existing[t]) for t in tokens)
        run.log(f"the merge of the existing LiDAR and camera boxes equals the existing late-fusion file in {same} of {len(tokens)} keyframes")
        del again, existing
        no_cam = late_merge(lidar_clean, {}, tokens)             # the camera branch delivers no box
        cam_gone_is_lidar = sum(same_boxes(no_cam[t], lidar_clean[t]) for t in tokens)
        put("camgone", "LF", no_cam, merged)
        del no_cam, lidar_clean
        put("lidargone", "LF", late_merge({}, camera, tokens), merged)      # the LiDAR branch delivers no box
        if ("thin25", "CP") in source:
            put("thin25", "LF", late_merge(read_results(source[("thin25", "CP")][0]), camera, tokens), merged)
        del camera
        run.set("result_files", files)
        run.set("assembly", dict(keyframes=counts, merge_reproduces_existing_file_keyframes=same,
                                 late_fusion_without_cameras_equals_lidar_boxes_keyframes=cam_gone_is_lidar))

        # ---- the devkit on every file, then the matching and the bootstrap
        devkit = os.path.join(run.raw, "devkit")
        for mn in (0, 30):
            if not os.path.exists(os.path.join(devkit, "eval_s3", f"summary_min{mn}_max0_all.json")):
                stream(run, [sys.executable, os.path.join(HERE, "evaluate.py"), "--dataroot", args.dataroot, "--results", folder,
                             "--out", os.path.join(devkit, "eval_s3"), "--min-range", str(mn), "--gt-scenes-from-results"],
                       keep=lambda l: not l.startswith(("Accumulating", "Calculating", "Saving", "Rendering")))
        # a broken build or a checkpoint that did not load shows here, before any interval is computed:
        # BEVFusion's LiDAR-only model is published well above the pillar CenterPoint on the full split
        quick = json.load(open(os.path.join(devkit, "eval_s3", "summary_min0_max0_all.json")))
        if "clean/BFL" in files and "clean/CP" in files:
            bfl, cp = quick["clean-BFL"]["mAP"], quick["clean-CP"]["mAP"]
            run.set("checkpoint_check", dict(BEVFusion_L_mAP=round(bfl, 4), CenterPoint_mAP=round(cp, 4), rule="BEVFusion-L mAP at least 0.8 x CenterPoint mAP"))
            if bfl < 0.8 * cp:
                raise RuntimeError(f"BEVFusion-L scores mAP {bfl:.3f} against CenterPoint's {cp:.3f} on the same keyframes: "
                                   "its detections are not valid (build or checkpoint loading)")
        plan = dict(populations=[dict(
            name=f"blob{args.blob:02d}", slices=[list(s) for s in bootstrap_ci.DEFAULT_SLICES],
            systems={k: dict(folder=FOLDER, config=os.path.splitext(v["file"])[0],
                             check=["eval_s3/summary_{slice}_all.json", os.path.splitext(v["file"])[0]]) for k, v in sorted(files.items())},
            comparisons=plan_comparisons(set(files)))])
        plan_path = os.path.join(run.summary, "plan.json")
        json.dump(plan, open(plan_path, "w"), indent=1)
        match_dir = os.path.join(run.raw, "matches")
        shutil.rmtree(match_dir, ignore_errors=True)
        stream(run, [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "match", "--dataroot", args.dataroot, "--results-root", results,
                     "--out", match_dir, "--only", FOLDER, "--gt-scenes-from-results", "--workers", "1"])
        stream(run, [sys.executable, os.path.join(HERE, "bootstrap_ci.py"), "boot", "--matches", match_dir, "--out", run.dir,
                     "--pilot", devkit, "--plan", plan_path, "--B", str(args.B), "--seed", str(args.seed), "--workers", str(args.workers),
                     "--redo"])      # the match tables were just rebuilt, so saved replicates are not reused
        check = os.path.join(run.summary, "check_against_devkit.csv")
        rows = list(csv.DictReader(open(check, newline=""))) if os.path.exists(check) else []
        if not rows:
            raise RuntimeError("the point estimates were not checked against the devkit evaluation")
        run.set("check_against_devkit", dict(values=len(rows), largest_abs_diff=max(float(r["abs_diff"]) for r in rows),
                                             frame_counts_equal=all(r["frames_devkit"] == r["frames_this_run"] for r in rows)))
        verdicts = two_part_table(run.dir, {("camgone/LF", "clean/CP")} if cam_gone_is_lidar == len(tokens) else set())
        full = json.load(open(os.path.join(devkit, "eval_s3", "summary_min0_max0_all.json")))
        headline = {k: dict(mAP=round(full[os.path.splitext(v["file"])[0]]["mAP"], 4), NDS=round(full[os.path.splitext(v["file"])[0]]["NDS"], 4),
                            mAVE=round(full[os.path.splitext(v["file"])[0]]["mAVE"], 4)) for k, v in sorted(files.items())}
        run.set("devkit_full_range", headline)
        for k, v in headline.items():
            run.log(f"devkit, full range, {k}: mAP {v['mAP']:.3f}  NDS {v['NDS']:.3f}  mAVE {v['mAVE']:.3f}")
        for r in verdicts:
            if r["range"] == "min0_max0" and r["metric"] == "mAP":
                run.log(f"two-part test, part {r['part']}, {r['fused_system']} against {r['reference']}: mAP difference "
                        f"{float(r['diff']):+.4f} [{float(r['ci_low']):+.4f}, {float(r['ci_high']):+.4f}] -> {r['verdict']}")

        # ---- latency of the model step, as in Step 2
        if args.time_frames > 0:
            time_rows = []
            for model, label in (("BF", "BEVFusion, camera + LiDAR, model step"), ("BFL", "BEVFusion, LiDAR only, model step")):
                out = os.path.join(run.raw, f"timing_{model}.json")
                if not os.path.exists(out):
                    stream(run, base + ["time", "--cfg", CFG[model], "--ckpt", ckpt[model], "--dataroot", args.dataroot, "--out", out,
                                        "--work-dir", os.path.join(work, "mm", f"time_{model}"), "--frames", str(args.time_frames),
                                        "--passes", str(args.time_passes), "--label", label, "--workers", "2"],
                           cwd=mm, env=env, keep=lambda l: l.startswith("STEP3_TIME") or ": pass " in l)
                time_rows.append(json.load(open(out))["summary"])
            with open(os.path.join(run.summary, "latency_bevfusion.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=[k for k in time_rows[0] if k != "first_keyframes"], extrasaction="ignore")
                w.writeheader()
                w.writerows(time_rows)

        run.finish(outputs_drive=run.dir,
                   notes=f"{len(tokens)} keyframes, {len(files)} result files, B = {args.B}; estimation on frames evaluated before")
    except Exception as exc:
        import traceback
        run.log("FAILED: " + traceback.format_exc())
        run.finish(status="failed", notes=str(exc)[:300], outputs_drive=run.dir)
        raise


if __name__ == "__main__":
    main()
