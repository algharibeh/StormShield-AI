"""Step 4: one archive per blob with the existing result files that the scoring reads.

Nothing is computed. For each blob that holds validation scenes, the result files of the earlier
measurements are cut to the validation keyframes of that blob and stored under fixed names:

  C.json  L.json  L+C.json  C+Rv.json  L+Rv.json  L+C+Rv.json    the late fusion's files (all sensors)
  L_sw1.json  L_thin25.json                                      the LiDAR detector under the two LiDAR degradations (Step 3)
  BF.json  BF_lidargone.json                                     BEVFusion with all sensors and with the LiDAR removed (Step 3)

provenance.json in each archive names the source file of every member and its SHA-256.

Usage:
  python scripts/step4_inputs.py --dataroot data/nuscenes --pilot DIR_WITH_fused_*.tar.xz [DIR ...] \
      --step3-blob01 RUN_DIR --step3-passes RUN_DIR --out OUT_DIR
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VAL_BLOBS = [1, 2, 3, 4, 5, 6, 8, 9, 10]
LATE = ["C", "L", "L+C", "C+Rv", "L+Rv", "L+C+Rv"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def find(dirs, name):
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--pilot", nargs="+", required=True, help="folders that hold the fused_*.tar.xz archives")
    ap.add_argument("--step3-blob01", required=True, help="run folder of Step 3 on blob 01")
    ap.add_argument("--step3-passes", required=True, help="run folder of the Step 3 passes on the other blobs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    meta = os.path.join(args.dataroot, args.version)
    from nuscenes.utils import splits
    scenes = json.load(open(os.path.join(meta, "scene.json")))
    names = sorted(s["name"] for s in scenes)
    blob_of = {n: i // 85 + 1 for i, n in enumerate(names)}       # trainval blobs hold 85 consecutive scenes
    scene_name = {s["token"]: s["name"] for s in scenes}
    val = set(splits.val)
    tokens = {b: set() for b in VAL_BLOBS}
    for s in json.load(open(os.path.join(meta, "sample.json"))):
        n = scene_name[s["scene_token"]]
        if n in val:
            tokens[blob_of[n]].add(s["token"])
    os.makedirs(args.out, exist_ok=True)
    total = 0
    for b in VAL_BLOBS:
        members, prov = {}, {}

        def put(name, results, source, digest):
            cut = {t: results[t] for t in sorted(tokens[b]) if t in results}
            if len(cut) != len(tokens[b]):
                raise RuntimeError(f"blob {b:02d} {name}: {len(cut)} of {len(tokens[b])} keyframes in {source}")
            members[name] = cut
            prov[name] = dict(source=source, sha256_of_source=digest, keyframes=len(cut), boxes=sum(map(len, cut.values())))

        arch, inner = ("fused_b1b10.tar.xz", "fused_b1b10") if b == 10 else ((f"fused_blob{b:02d}.tar.xz", "fused" if b == 1 else f"fused_blob{b:02d}"))
        path = find(args.pilot, arch)
        with tarfile.open(path, "r:xz") as tf:
            for cfg in LATE:
                raw = tf.extractfile(f"{inner}/{cfg}.json").read()
                put(f"{cfg}.json", json.loads(raw)["results"], f"{arch}:{inner}/{cfg}.json", sha(raw))
        if b == 1:
            with tarfile.open(find(args.pilot, "fused_sw1.tar.xz"), "r:xz") as tf:
                raw = tf.extractfile("fused_sw1/L.json").read()
                put("L_sw1.json", json.loads(raw)["results"], "fused_sw1.tar.xz:fused_sw1/L.json", sha(raw))
            det = os.path.join(args.step3_blob01, "raw", "detections")
        else:
            det = os.path.join(args.step3_passes, "raw", "detections", f"blob{b:02d}")
        for name, src in (("L_sw1.json", "CP_sw1"), ("L_thin25.json", "CP_thin25"), ("BF.json", "BF_clean"), ("BF_lidargone.json", "BF_lidar_none")):
            if name in members:
                continue
            p = os.path.join(det, src + ".json.gz")
            raw = gzip.open(p, "rb").read()
            run = os.path.basename(os.path.normpath(args.step3_blob01 if b == 1 else args.step3_passes))
            put(name, json.loads(raw)["results"], f"{run}:raw/detections/{'' if b == 1 else f'blob{b:02d}/'}{src}.json.gz", sha(open(p, "rb").read()))
        out = os.path.join(args.out, f"s4in_blob{b:02d}.zip")
        with zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name, res in members.items():
                z.writestr(name, json.dumps({"results": res}))
            z.writestr("provenance.json", json.dumps(dict(blob=b, keyframes=len(tokens[b]), members=prov), indent=1))
        os.replace(out + ".part", out)
        total += len(tokens[b])
        print(f"blob {b:02d}: {len(tokens[b])} keyframes, {len(members)} files, {os.path.getsize(out) / 1e6:.1f} MB", flush=True)
    print("validation keyframes in all archives:", total)


if __name__ == "__main__":
    main()
