"""Step 4: the radar input of the radar-only detector.

For every keyframe, the returns of the five radars over the keyframe's sweep and the sweeps before
it are moved into the keyframe's LiDAR frame and written as one float32 file of eight columns:

  x, y, z, radar cross-section, vx, vy, age, flag

x, y, z      position in the LiDAR frame of the keyframe (the vehicle's own motion between the sweep
             and the keyframe is removed with the recorded ego poses)
vx, vy       the ego-motion-compensated radial velocity of the return, rotated into the same frame
age          seconds between the sweep and the keyframe
flag         1 when the return would pass the devkit's default filters, else 0 (all returns are kept)

The file takes the name of the keyframe's LiDAR file, so that an info file written for the LiDAR
detector reads the radar input when its point folder is set to the output folder. docs/STEP4_PLAN.md
states the choices.

  bins    write the files and a table with one row per keyframe
  check   the two checks of the plan, on a sample of annotated keyframes: how many annotated boxes
          hold a return with one sweep and with all sweeps, and the measured radial velocity against
          the annotated velocity, with and without the rotation into the LiDAR frame

Usage:
  python scripts/step4_radar_data.py bins  --dataroot data/nuscenes --out data/radar_acc --sweeps 6
  python scripts/step4_radar_data.py check --dataroot data/nuscenes --sweeps 6 --keyframes 400 --out check.json
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from pyquaternion import Quaternion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
COLUMNS = ["x", "y", "z", "rcs", "vx", "vy", "age", "flag"]
# the binary layout of a nuScenes radar file (devkit, RadarPointCloud.from_file)
PCD_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("dyn_prop", "i1"), ("id", "<i2"), ("rcs", "<f4"),
                      ("vx", "<f4"), ("vy", "<f4"), ("vx_comp", "<f4"), ("vy_comp", "<f4"), ("is_quality_valid", "i1"),
                      ("ambig_state", "i1"), ("x_rms", "i1"), ("y_rms", "i1"), ("invalid_state", "i1"), ("pdh0", "i1"),
                      ("vx_rms", "i1"), ("vy_rms", "i1")])
PCD_FIELDS = "x y z dyn_prop id rcs vx vy vx_comp vy_comp is_quality_valid ambig_state x_rms y_rms invalid_state pdh0 vx_rms vy_rms"
PCD_SIZES = "4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1"


FLOAT_FIELDS = [k for k in PCD_DTYPE.names if PCD_DTYPE[k].kind == "f"]
STATS = {"marked_empty": 0}                                              # files read in this process that were marked as holding no return


def read_radar(path):
    """All returns of one radar file as a structured array, without any filter."""
    with open(path, "rb") as fh:
        raw = fh.read()
    end = raw.index(b"DATA binary\n") + len(b"DATA binary\n")
    head = {}
    for line in raw[:end].decode("ascii", "replace").splitlines():
        if line and not line.startswith("#"):
            k, _, v = line.partition(" ")
            head[k] = v.strip()
    if head.get("FIELDS") != PCD_FIELDS or head.get("SIZE") != PCD_SIZES:
        raise ValueError(f"{path}: unexpected radar file layout")
    n = int(head["POINTS"])
    if len(raw) - end < n * PCD_DTYPE.itemsize:
        raise ValueError(f"{path}: {len(raw) - end} data bytes for {n} points")
    p = np.frombuffer(raw, dtype=PCD_DTYPE, count=n, offset=end)         # some files carry bytes after the last point; the devkit ignores them too
    if n and any(np.isnan(p[k][0]) for k in FLOAT_FIELDS):               # the devkit's rule: a NaN in the first point marks a file with no return
        STATS["marked_empty"] += 1
        return p[:0]
    return p


def default_flag(p):
    """The devkit's default filters: valid state, dynamic property 0 to 6, ambiguity state 3."""
    return (p["invalid_state"] == 0) & (p["dyn_prop"] >= 0) & (p["dyn_prop"] <= 6) & (p["ambig_state"] == 3)


def _rt(rec):
    return Quaternion(rec["rotation"]).rotation_matrix, np.asarray(rec["translation"], dtype=np.float64)


_N = {}


def accumulate(sample_token, sweeps, detail=False):
    """The radar input of one keyframe. Returns (array [n, 8], number of sweep files read, files missing);
    with detail also the radar index of every return and the five radar origins in the LiDAR frame."""
    nusc, root = _N["nusc"], _N["root"]
    sample = nusc.get("sample", sample_token)
    ref = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    r_cs_ref, t_cs_ref = _rt(nusc.get("calibrated_sensor", ref["calibrated_sensor_token"]))
    r_ep_ref, t_ep_ref = _rt(nusc.get("ego_pose", ref["ego_pose_token"]))
    out, which, origins = [], [], []
    read = missing = 0
    for ci, ch in enumerate(RADARS):
        sd = nusc.get("sample_data", sample["data"][ch])
        origin = None
        for _ in range(sweeps):
            path = os.path.join(root, sd["filename"])
            if os.path.exists(path):
                p = read_radar(path)
                read += 1
                r_cs, t_cs = _rt(nusc.get("calibrated_sensor", sd["calibrated_sensor_token"]))
                r_ep, t_ep = _rt(nusc.get("ego_pose", sd["ego_pose_token"]))
                rot = r_cs_ref.T @ r_ep_ref.T @ r_ep @ r_cs                       # radar frame at the sweep -> LiDAR frame at the keyframe
                shift = r_cs_ref.T @ (r_ep_ref.T @ (r_ep @ t_cs + t_ep - t_ep_ref) - t_cs_ref)
                if origin is None:
                    origin = shift
                xyz = np.stack([p["x"], p["y"], p["z"]], 1).astype(np.float64) @ rot.T + shift
                vel = np.stack([p["vx_comp"], p["vy_comp"], np.zeros(len(p))], 1).astype(np.float64) @ rot.T
                age = np.full(len(p), (ref["timestamp"] - sd["timestamp"]) / 1e6)
                out.append(np.column_stack([xyz, p["rcs"], vel[:, :2], age, default_flag(p)]))
                which.append(np.full(len(p), ci))
            else:
                missing += 1
            if not sd["prev"]:
                break
            sd = nusc.get("sample_data", sd["prev"])
        origins.append(origin if origin is not None else np.full(3, np.nan))
    arr = np.concatenate(out).astype(np.float32) if out else np.zeros((0, len(COLUMNS)), np.float32)
    if detail:
        return arr, read, missing, (np.concatenate(which) if which else np.zeros(0, int)), np.stack(origins)
    return arr, read, missing


def _bin_one(job):
    token, out_dir, sweeps = job
    nusc = _N["nusc"]
    sample = nusc.get("sample", token)
    name = os.path.basename(nusc.get("sample_data", sample["data"]["LIDAR_TOP"])["filename"])
    marked = STATS["marked_empty"]
    arr, read, missing = accumulate(token, sweeps)
    marked = STATS["marked_empty"] - marked
    finite = np.isfinite(arr).all(1)                         # a return with a value that is not a number is not an input
    dropped = int((~finite).sum())
    if dropped:
        arr = arr[finite]
    n, ok = len(arr), int(arr[:, 7].sum()) if len(arr) else 0
    now = int((np.abs(arr[:, 6]) < 0.05).sum()) if n else 0
    if n == 0:
        arr = np.zeros((1, len(COLUMNS)), np.float32)        # one zero point at the origin: the network needs an input
    path = os.path.join(out_dir, name)
    arr.tofile(path + ".part")
    os.replace(path + ".part", path)
    return dict(token=token, scene=nusc.get("scene", sample["scene_token"])["name"], file=name, returns=n,
                returns_passing_default_filters=ok, returns_of_the_keyframe_sweep=now, sweep_files_read=read,
                sweep_files_missing=missing, sweep_files_marked_empty=marked, returns_dropped_not_finite=dropped, empty=int(n == 0))


def keyframes_with_radar(nusc, root, scenes=None):
    """Keyframes whose five radar keyframe files are on disk, in scene order."""
    toks = []
    for s in nusc.sample:
        if scenes is not None and nusc.get("scene", s["scene_token"])["name"] not in scenes:
            continue
        if all(os.path.exists(os.path.join(root, nusc.get("sample_data", s["data"][ch])["filename"])) for ch in RADARS):
            toks.append(s["token"])
    return toks


def cmd_bins(args):
    from common import load_nusc
    nusc = load_nusc(args.dataroot, args.version)
    _N.update(nusc=nusc, root=args.dataroot)
    scenes = None
    if args.blob:                                    # trainval blobs hold 85 consecutive scenes
        names = sorted(s["name"] for s in nusc.scene)
        scenes = set(names[(args.blob - 1) * 85:args.blob * 85])
    toks = keyframes_with_radar(nusc, args.dataroot, scenes)
    if args.limit:
        toks = toks[:args.limit]
    os.makedirs(args.out, exist_ok=True)
    jobs = [(t, args.out, args.sweeps) for t in toks]
    t0 = time.time()
    rows = []
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap(_bin_one, jobs, chunksize=64)):
                rows.append(r)
                if (i + 1) % 5000 == 0:
                    print(f"{i + 1} of {len(jobs)} keyframes, {time.time() - t0:.0f} s", flush=True)
    else:
        for i, j in enumerate(jobs):
            rows.append(_bin_one(j))
            if (i + 1) % 2000 == 0:
                print(f"{i + 1} of {len(jobs)} keyframes, {time.time() - t0:.0f} s", flush=True)
    with open(args.table + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(args.table + ".part", args.table)
    ret = np.array([r["returns"] for r in rows])
    info = dict(blob=args.blob or None, keyframes=len(rows), keyframes_in_metadata=len(nusc.sample), sweeps=args.sweeps, columns=COLUMNS,
                returns_median=float(np.median(ret)), returns_p05=float(np.percentile(ret, 5)), returns_p95=float(np.percentile(ret, 95)),
                returns_of_the_keyframe_sweep_median=float(np.median([r["returns_of_the_keyframe_sweep"] for r in rows])),
                share_passing_default_filters=float(sum(r["returns_passing_default_filters"] for r in rows) / max(1, ret.sum())),
                empty_keyframes=int(sum(r["empty"] for r in rows)),
                sweep_files_read=int(sum(r["sweep_files_read"] for r in rows)),
                sweep_files_missing=int(sum(r["sweep_files_missing"] for r in rows)),
                sweep_files_marked_empty=int(sum(r["sweep_files_marked_empty"] for r in rows)),
                returns_dropped_not_finite=int(sum(r["returns_dropped_not_finite"] for r in rows)), seconds=round(time.time() - t0, 1))
    if args.summary:
        json.dump(info, open(args.summary, "w"), indent=1)
    print("STEP4_BINS " + json.dumps(info), flush=True)


def cmd_check(args):
    from nuscenes.eval.detection.utils import category_to_detection_name
    from common import load_nusc, points_in_box_bev, box_yaw
    nusc = load_nusc(args.dataroot, args.version)
    _N.update(nusc=nusc, root=args.dataroot)
    toks = keyframes_with_radar(nusc, args.dataroot)
    step = max(1, len(toks) // args.keyframes)
    toks = toks[::step][:args.keyframes]
    boxes = with1 = withn = annot = 0
    same_reader = 0
    e_rot, e_raw = [], []
    for token in toks:
        sample = nusc.get("sample", token)
        ref = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        r_cs, t_cs = _rt(nusc.get("calibrated_sensor", ref["calibrated_sensor_token"]))
        r_ep, t_ep = _rt(nusc.get("ego_pose", ref["ego_pose_token"]))
        to_lidar = lambda g: (np.asarray(g, float) - t_ep) @ r_ep @ r_cs - t_cs @ r_cs          # global point -> LiDAR frame
        rot = (r_ep @ r_cs).T                                                                  # global vector -> LiDAR frame
        one, _, _ = accumulate(token, 1)
        allp, _, _, which, origins = accumulate(token, args.sweeps, detail=True)
        # the raw velocity columns of the same returns, as if no rotation were needed
        raw_v = []
        for ci, ch in enumerate(RADARS):
            sd = nusc.get("sample_data", sample["data"][ch])
            for _ in range(args.sweeps):
                path = os.path.join(args.dataroot, sd["filename"])
                if os.path.exists(path):
                    p = read_radar(path)
                    raw_v.append(np.stack([p["vx_comp"], p["vy_comp"]], 1))
                    if same_reader < 50:                                # the fast reader against the devkit's
                        from nuscenes.utils.data_classes import RadarPointCloud
                        d = RadarPointCloud.from_file(path, invalid_states=list(range(18)), dynprop_states=list(range(8)),
                                                      ambig_states=list(range(5))).points
                        assert d.shape[1] == len(p) and np.allclose(d[0], p["x"]) and np.allclose(d[8], p["vx_comp"]) \
                            and np.allclose(d[5], p["rcs"]) and np.array_equal(d[14], p["invalid_state"]), path
                        same_reader += 1
                if not sd["prev"]:
                    break
                sd = nusc.get("sample_data", sd["prev"])
        raw_v = np.concatenate(raw_v) if raw_v else np.zeros((0, 2))
        assert len(raw_v) == len(allp)
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            if category_to_detection_name(ann["category_name"]) is None or ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:
                continue
            c = to_lidar(ann["translation"])
            yaw = box_yaw(ann["rotation"]) - box_yaw(list(Quaternion(matrix=r_ep @ r_cs)))
            wl = ann["size"][:2]
            boxes += 1
            annot += ann["num_radar_pts"] >= 1
            in1 = points_in_box_bev(one[:, :2], c[:2], wl, yaw, margin=0.5) if len(one) else np.zeros(0, bool)
            inn = points_in_box_bev(allp[:, :2], c[:2], wl, yaw, margin=0.5) if len(allp) else np.zeros(0, bool)
            with1 += bool(in1.any())
            withn += bool(inn.any())
            v = nusc.box_velocity(ann_token)
            if np.any(np.isnan(v)) or np.hypot(v[0], v[1]) < 2.0:
                continue
            v_l = (v @ rot.T)[:2]
            sel = inn & (np.abs(allp[:, 6]) < 0.05)                    # returns of the keyframe's own sweep
            for i in np.nonzero(sel)[0]:
                u = allp[i, :2] - origins[which[i]][:2]
                u = u / max(np.linalg.norm(u), 1e-6)
                want = (v_l @ u) * u
                e_rot.append(float(np.linalg.norm(allp[i, 4:6] - want)))
                e_raw.append(float(np.linalg.norm(raw_v[i] - want)))
    out = dict(keyframes=len(toks), sweeps=args.sweeps, annotated_boxes=boxes,
               share_with_a_return_in_the_annotation=annot / max(1, boxes),
               share_with_a_return_one_sweep=with1 / max(1, boxes), share_with_a_return_all_sweeps=withn / max(1, boxes),
               returns_in_moving_boxes=len(e_rot),
               velocity_error_median_rotated=float(np.median(e_rot)) if e_rot else None,
               velocity_error_median_not_rotated=float(np.median(e_raw)) if e_raw else None,
               velocity_error_p90_rotated=float(np.percentile(e_rot, 90)) if e_rot else None,
               files_compared_with_the_devkit_reader=same_reader)
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)
    print("STEP4_CHECK " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["bins", "check"])
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--sweeps", type=int, default=6)
    ap.add_argument("--out", default="")
    ap.add_argument("--table", default="radar_keyframes.csv")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--blob", type=int, default=0, help="bins: only the keyframes of this trainval blob")
    ap.add_argument("--summary", default="", help="bins: also write the summary line to this file")
    ap.add_argument("--keyframes", type=int, default=400)
    args = ap.parse_args()
    {"bins": cmd_bins, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
