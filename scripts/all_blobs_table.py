"""One table over every nuScenes trainval blob that has been evaluated.

Reads the per-blob devkit summaries and prints, for each blob, the velocity
error (mAVE) of the camera and the LiDAR + camera systems with and without
radar velocity, at full range and beyond 30 m, plus mAP. The last rows are
means weighted by the number of validation frames; they are NOT a pooled
devkit evaluation (that would need one run over all frames together).

Blob 01 comes from results/eval (+ eval_la), blob 10 from the night slice of
results/eval_b1b10 (all blob 10 validation scenes are night scenes; three
classes are absent there, so its raw devkit means are padded), the other blobs
from results/eval_blobNN (+ _la).

Usage:
  python scripts/all_blobs_table.py [--out results/all_blobs_summary.json]
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    p = os.path.join(ROOT, "results", path)
    return json.load(open(p)) if os.path.exists(p) else None


def sources(blob):
    if blob == 1:
        return "eval", "eval_la", "all"
    if blob == 10:
        return "eval_b1b10", "eval_b1b10_la", "night"
    return f"eval_blob{blob:02d}", f"eval_blob{blob:02d}_la", "all"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "all_blobs_summary.json"))
    args = ap.parse_args()

    rows = []
    for blob in range(1, 11):
        base, la, sl = sources(blob)
        full, far = load(f"{base}/summary_min0_max0_{sl}.json"), load(f"{base}/summary_min30_max0_{sl}.json")
        if not full or not far:
            continue
        la_full, la_far = load(f"{la}/summary_min0_max0_{sl}.json") or {}, load(f"{la}/summary_min30_max0_{sl}.json") or {}
        row = {"blob": blob, "frames": full["L+C"]["samples"], "mAP_LC": full["L+C"]["mAP"], "NDS_LC": full["L+C"]["NDS"],
               "NDS_LCRv": full["L+C+Rv"]["NDS"], "mAP_LCR": full["L+C+R"]["mAP"]}
        for tag, s, l in (("full", full, la_full), ("far", far, la_far)):
            row[f"C_{tag}"], row[f"CRv_{tag}"] = s["C"]["mAVE"], s["C+Rv"]["mAVE"]
            row[f"LC_{tag}"], row[f"LCRv_{tag}"] = s["L+C"]["mAVE"], s["L+C+Rv"]["mAVE"]
            row[f"LCRa_{tag}"] = l["L+C+Ra"]["mAVE"] if "L+C+Ra" in l else None
        rows.append(row)

    def pct(a, b):
        return 100.0 * (b - a) / a

    print(f"{'blob':>4} {'frames':>6} {'mAP':>6} | {'C':>6} {'C+Rv':>6} {'%':>6} | {'L+C':>6} {'+Rv':>6} {'%':>6} {'+Ra':>6} | "
          f"{'L+C far':>7} {'+Rv':>6} {'%':>6} {'+Ra':>6} {'%':>6} | {'C far %':>7}")
    for r in rows:
        ra = r["LCRa_full"]; raf = r["LCRa_far"]
        print(f"{r['blob']:4d} {r['frames']:6d} {r['mAP_LC']:6.3f} | {r['C_full']:6.3f} {r['CRv_full']:6.3f} {pct(r['C_full'], r['CRv_full']):+6.1f} | "
              f"{r['LC_full']:6.3f} {r['LCRv_full']:6.3f} {pct(r['LC_full'], r['LCRv_full']):+6.1f} {ra if ra is None else format(ra, '6.3f')} | "
              f"{r['LC_far']:7.3f} {r['LCRv_far']:6.3f} {pct(r['LC_far'], r['LCRv_far']):+6.1f} {raf if raf is None else format(raf, '6.3f')} "
              f"{'' if raf is None else format(pct(r['LC_far'], raf), '+6.1f')} | {pct(r['C_far'], r['CRv_far']):+7.1f}")

    n = sum(r["frames"] for r in rows)
    w = lambda k: sum(r[k] * r["frames"] for r in rows if r[k] is not None) / sum(r["frames"] for r in rows if r[k] is not None)
    mean = {k: w(k) for k in rows[0] if k not in ("blob", "frames")}
    print(f"\nframe-weighted means over {len(rows)} blobs, {n} validation frames (not a pooled devkit run):")
    for name, a, b in (("camera, full range", "C_full", "CRv_full"), ("camera, beyond 30 m", "C_far", "CRv_far"),
                       ("LiDAR + camera, full range, fixed weight", "LC_full", "LCRv_full"),
                       ("LiDAR + camera, beyond 30 m, fixed weight", "LC_far", "LCRv_far"),
                       ("LiDAR + camera, full range, distance-aware", "LC_full", "LCRa_full"),
                       ("LiDAR + camera, beyond 30 m, distance-aware", "LC_far", "LCRa_far")):
        print(f"  {name:45s} {mean[a]:.3f} -> {mean[b]:.3f}  ({pct(mean[a], mean[b]):+.1f} %)")
    print(f"  mAP of LiDAR + camera {mean['mAP_LC']:.3f}, with re-scoring {mean['mAP_LCR']:.3f}; NDS {mean['NDS_LC']:.3f} -> {mean['NDS_LCRv']:.3f} with radar velocity")
    wins = sum(r["LCRv_far"] < r["LC_far"] for r in rows)
    print(f"  blobs where radar velocity lowers the far-range LiDAR + camera error: {wins} of {len(rows)}")

    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    json.dump({"blobs": rows, "frame_weighted_mean": mean, "frames": n}, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
