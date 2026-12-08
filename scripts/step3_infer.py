"""Step 3: one detector under one sensor failure, inside the MMDetection3D environment.

Three commands, each on one (config, checkpoint, condition):

  infer   run the detector on the keyframes of a split and write a nuScenes-format results JSON
  audit   run only the data pipeline on the first keyframes and record what the failure did to the
          inputs: number of LiDAR points and image statistics, against the unchanged pipeline
  time    per-keyframe latency of the model step, peak GPU memory and parameter count, measured as
          in step2_cost.py

The conditions are defined in step3_failures.py. The script is called by step3_run.py, from the
root of the MMDetection3D repository.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import statistics
import sys
import time

import numpy as np

os.environ["MPLBACKEND"] = "Agg"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.getcwd())          # the MMDetection3D root, for projects.BEVFusion


def make_cfg(args, condition):
    from mmengine.config import Config
    import step3_failures
    cfg = Config.fromfile(args.cfg)
    ann = f"nuscenes_infos_{args.split}.pkl"
    ds = cfg.test_dataloader.dataset
    ds.ann_file = ann
    ds.data_root = args.dataroot
    if args.frames:
        ds.indices = int(args.frames)              # the first keyframes of the info file
    cfg.test_dataloader.num_workers = args.workers
    cfg.test_dataloader.persistent_workers = False
    cfg.test_dataloader.batch_size = 1
    cfg.test_evaluator.ann_file = os.path.join(args.dataroot, ann)
    cfg.test_evaluator.data_root = args.dataroot
    cfg.randomness = dict(seed=args.seed)
    cfg.launcher = "none"
    if cfg.model.get("img_backbone") is not None:
        cfg.model.img_backbone.init_cfg = None     # every weight comes from the checkpoint; no ImageNet download
    imports = list((cfg.get("custom_imports") or {}).get("imports", []))
    cfg.custom_imports = dict(imports=imports + ["step3_failures"], allow_failed_imports=False)
    cond = step3_failures.apply_condition(cfg, condition, seed=args.seed)
    return cfg, cond


def cmd_infer(args):
    from mmengine.runner import Runner
    cfg, cond = make_cfg(args, args.condition)
    prefix = os.path.join(args.work_dir, "format")
    shutil.rmtree(prefix, ignore_errors=True)
    cfg.test_evaluator.format_only = True
    cfg.test_evaluator.jsonfile_prefix = prefix
    cfg.load_from = args.ckpt
    cfg.work_dir = args.work_dir
    os.makedirs(args.work_dir, exist_ok=True)
    cfg.dump(os.path.join(args.work_dir, "config_used.py"))
    runner = Runner.from_cfg(cfg)
    t0 = time.time()
    runner.test()
    seconds = time.time() - t0
    found = glob.glob(os.path.join(prefix, "**", "results_nusc.json"), recursive=True)
    if not found:
        raise SystemExit("no results_nusc.json was written")
    frames = len(json.load(open(found[0]))["results"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    shutil.copyfile(found[0], args.out + ".part")
    os.replace(args.out + ".part", args.out)
    info = dict(condition=args.condition, definition=cond["text"], config=os.path.basename(args.cfg),
                checkpoint=os.path.basename(args.ckpt), split=args.split, keyframes=frames, seed=args.seed,
                test_loop_seconds=round(seconds, 1), seconds_per_keyframe=round(seconds / max(frames, 1), 4),
                pipeline=[t["type"] for t in cfg.test_dataloader.dataset.pipeline], model_type=cfg.model.type)
    json.dump(info, open(os.path.splitext(args.out)[0] + ".info.json", "w"), indent=1)
    print("STEP3_INFER " + json.dumps(info), flush=True)


def cmd_audit(args):
    """The inputs the model would receive, with and without the failure, on the same keyframes. NumPy's
    global generator is reseeded before each keyframe so that both pipelines draw the same sweeps."""
    from mmengine.registry import init_default_scope
    from mmdet3d.registry import DATASETS
    rows = []
    sets = {}
    for name in ("clean", args.condition):
        cfg, _ = make_cfg(args, name)
        init_default_scope(cfg.get("default_scope", "mmdet3d"))
        sets[name] = DATASETS.build(cfg.test_dataloader.dataset)
    n = min(args.frames or 20, len(sets["clean"]))
    for i in range(n):
        row = dict(condition=args.condition, config=os.path.basename(args.cfg), index=i)
        for name, ds in sets.items():
            np.random.seed(1000 + i)
            inp = ds[i]["inputs"]
            row[f"points_{name}"] = int(inp["points"].shape[0])
            if "img" in inp:
                img = inp["img"].float()
                row[f"image_mean_{name}"] = float(img.mean())
                row[f"image_max_{name}"] = float(img.max())
        row["points_kept_fraction"] = row[f"points_{args.condition}"] / max(row["points_clean"], 1)
        rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: (k not in ("condition", "config", "index"), k)))
        w.writeheader()
        w.writerows(rows)
    kept = [r["points_kept_fraction"] for r in rows]
    print("STEP3_AUDIT " + json.dumps(dict(condition=args.condition, config=os.path.basename(args.cfg), keyframes=n,
                                           kept_min=min(kept), kept_mean=float(np.mean(kept)), kept_max=max(kept),
                                           image_max=max((r.get(f"image_max_{args.condition}", float("nan")) for r in rows)))),
          flush=True)


def cmd_time(args):
    import torch
    from step2_cost import build, pct, time_model

    class Log:
        def log(self, m):
            print(m, flush=True)

    cfg, _ = make_cfg(args, "clean")
    cfg.test_dataloader.dataset.pop("indices", None)
    os.makedirs(args.work_dir, exist_ok=True)
    path = os.path.join(args.work_dir, "config_timed.py")
    cfg.dump(path)
    model, loader, params, _ = build(path, args.ckpt, args.dataroot, 1, args.workers)
    ms, _, mem, tokens = time_model(Log(), args.label, model, loader, torch, args.frames or 300, args.warmup, args.passes)
    flat = [x for p in ms for x in p]
    out = dict(label=args.label, config=os.path.basename(args.cfg), checkpoint=os.path.basename(args.ckpt),
               gpu=torch.cuda.get_device_name(0), n=len(flat), median_ms=statistics.median(flat), p95_ms=pct(flat, 95),
               p99_ms=pct(flat, 99), mean_ms=float(np.mean(flat)), min_ms=float(np.min(flat)), max_ms=float(np.max(flat)),
               parameters=params, passes=args.passes, warmup=args.warmup, first_keyframes=[k[0][0] for k in tokens[:5]], **mem)
    json.dump(dict(summary=out, per_keyframe_ms=ms), open(args.out, "w"))
    print("STEP3_TIME " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["infer", "audit", "time"])
    ap.add_argument("--cfg", required=True, help="config path, relative to the MMDetection3D root")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--condition", default="clean")
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-dir", default="/content/work/step3")
    ap.add_argument("--frames", type=int, default=0, help="infer: first N keyframes (0 = all); audit and time: how many")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--label", default="model")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args()
    {"infer": cmd_infer, "audit": cmd_audit, "time": cmd_time}[args.cmd](args)


if __name__ == "__main__":
    main()
