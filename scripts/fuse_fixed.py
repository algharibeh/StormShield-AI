"""Late fusion with settings fixed in advance: nothing is fitted.

For the keyframes of one official split that have LiDAR and camera detections and whose
files are on disk, writes
  C, L             the detections as they came
  C+Rv, L+Rv       the same boxes with radar velocity (camera: radar velocity taken outright;
                   LiDAR: blended at the given weight)
  L+C, L+C+Rv      LiDAR and camera boxes merged by the default rule, without and with radar velocity
The blend weight is an argument (0.1 is the value every blob fitted on its training frames).
The re-scored configurations need a fitted model and are not produced here. This is the
fusion used for the confirmation set, where fitting anything would defeat the purpose.

Usage:
  python scripts/fuse_fixed.py --dataroot data/nuscenes --lidar detections/centerpoint_train_blob07.json \
      --camera detections/fcos3d_train_blob07.json --out results/fused_blob07 --split train --blend-a 0.1
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import fuse
from common import available_samples, load_nusc, load_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--lidar", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--blend-a", type=float, required=True, help="fixed weight a in v = (1-a) v_lidar + a v_radar")
    args = ap.parse_args()

    fuse.MERGE_MODE = "lidar-primary"
    nusc = load_nusc(args.dataroot, args.version)
    lidar, _ = load_results(args.lidar)
    camera, _ = load_results(args.camera)
    have = set(lidar) & set(camera)
    tokens = [t for t in available_samples(nusc, args.split) if t in have]
    print(f"{args.split} keyframes with detections and files on disk: {len(tokens)}; fixed blend weight a = {args.blend_a}")
    if not tokens:
        sys.exit("no keyframe to fuse")

    boxes, _, _ = fuse.build_rows(nusc, tokens, {"lidar": lidar, "camera": camera}, with_gt=False)
    mod = np.array([b["_modality"] for b in boxes])
    for name, m, uc, ul in (("C", "camera", True, False), ("L", "lidar", False, True)):
        chosen = [b for b, s in zip(boxes, mod == m) if s]
        scores = [b["detection_score"] for b in chosen]
        fuse.write_config(os.path.join(args.out, f"{name}.json"), chosen, scores, tokens, "raw", 0.0, uc, ul, False, merge=False)
        fuse.write_config(os.path.join(args.out, f"{name}+Rv.json"), chosen, scores, tokens, "radar", args.blend_a, uc, ul, True, merge=False)
    scores = [b["detection_score"] for b in boxes]
    fuse.write_config(os.path.join(args.out, "L+C.json"), boxes, scores, tokens, "raw", 0.0, True, True, False, merge=True)
    fuse.write_config(os.path.join(args.out, "L+C+Rv.json"), boxes, scores, tokens, "radar", args.blend_a, True, True, True, merge=True)


if __name__ == "__main__":
    main()
