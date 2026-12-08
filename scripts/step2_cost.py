"""Step 2: what the late-fusion pipeline costs on one GPU.

Measures, on the validation keyframes present on disk:
  - the LiDAR detector (CenterPoint) and the camera detector (FCOS3D, the six images of a
    keyframe as one batch), each alone: latency per keyframe of the model step (transfer to
    the GPU, pre-processing on the device, network, box decoding and NMS), peak GPU memory
    and parameter count; the CPU data pipeline (file reading and CPU transforms) is timed
    separately because it depends on the disk;
  - both detectors loaded together and started at the same moment on the one GPU from two
    threads: the measured latency of the pair;
  - the fusion step on the CPU, per keyframe, from the detection files that already exist:
    reading the five radar files, attaching radar returns to boxes, merging LiDAR and camera
    boxes, blending velocity, and the logistic re-scoring.

Every latency is measured over the same keyframes in several passes and reported as median,
95th and 99th percentile. Three totals are derived per configuration: sequential (sum of the
branches), the parallel bound (slowest branch plus the fusion step), and the measured pair.

This script runs inside the MMDetection3D environment of the Colab notebook
colab/step2_cost.ipynb and writes a recorded run (run_registry.py).
"""
import argparse
import csv
import json
import os
import statistics
import sys
import threading
import time

import numpy as np

os.environ["MPLBACKEND"] = "Agg"   # no display here; Colab's inline backend is unknown to this environment

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from run_registry import Run  # noqa: E402


def pct(xs, q):
    return float(np.percentile(np.asarray(xs, dtype=float), q))


def stats_row(component, device, xs_ms, note=""):
    return dict(component=component, device=device, n=len(xs_ms), median_ms=statistics.median(xs_ms),
                p95_ms=pct(xs_ms, 95), p99_ms=pct(xs_ms, 99), mean_ms=float(np.mean(xs_ms)),
                min_ms=float(np.min(xs_ms)), max_ms=float(np.max(xs_ms)), note=note)


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def build(cfg_path, ckpt, dataroot, batch_size, workers):
    """Model on the GPU and a test dataloader over the validation infos on disk, in file order."""
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmdet3d.apis import init_model
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(cfg_path)
    init_default_scope("mmdet3d")
    dl = cfg.test_dataloader
    dl.dataset.data_root = dataroot
    dl.dataset.ann_file = "nuscenes_infos_val.pkl"
    dl.batch_size = batch_size
    dl.num_workers = workers
    dl.persistent_workers = False
    dl.sampler = dict(type="DefaultSampler", shuffle=False)
    loader = Runner.build_dataloader(dl)
    model = init_model(cfg, ckpt, device="cuda:0")
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    return model, loader, params, torch


def keyframes_of(data, per_keyframe):
    """Index of the keyframe each item of a batch belongs to. The image-based dataset numbers its
    items image by image, six per keyframe in file order; the LiDAR dataset numbers keyframes."""
    return [int(s.metainfo["sample_idx"]) // per_keyframe for s in data["data_samples"]]


def cameras_of(data):
    # a multi-view sample carries a list of six paths, not one path: it has no single camera name
    paths = [s.metainfo.get("img_path", "") for s in data["data_samples"]]
    return [os.path.basename(p).split("__")[1] if isinstance(p, str) and "__" in p else "" for p in paths]


def time_pipeline(dataset, keyframes, per_keyframe):
    """CPU time to read and transform the inputs of one keyframe, measured in this process with no
    worker running ahead: dataset[i] for the LiDAR sample, or for its six images."""
    out = []
    for k in keyframes:
        t0 = time.perf_counter()
        for j in range(per_keyframe):
            dataset[k * per_keyframe + j]
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def time_model(run, name, model, loader, torch, frames, warmup, passes, per_keyframe=1):
    """Per-keyframe latency of model.test_step, `passes` times over the same frames. The wait for the
    next batch is recorded too, but loader workers read ahead while the model runs, so that wait is
    not the cost of the data pipeline (time_pipeline measures that)."""
    model_ms, data_ms, first_tokens = [[] for _ in range(passes)], [[] for _ in range(passes)], []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for p in range(passes):
        it = iter(loader)
        for i in range(warmup + frames):
            t0 = time.perf_counter()
            try:
                data = next(it)
            except StopIteration:
                break
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            with torch.no_grad():
                model.test_step(data)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            if i >= warmup:
                model_ms[p].append((t3 - t2) * 1e3)
                data_ms[p].append((t1 - t0) * 1e3)
                if p == 0:
                    first_tokens.append((keyframes_of(data, per_keyframe), cameras_of(data)))
        del it
        run.log(f"{name}: pass {p + 1}/{passes}, {len(model_ms[p])} keyframes, median {statistics.median(model_ms[p]):.1f} ms")
    mem = dict(peak_allocated_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
               peak_reserved_mb=torch.cuda.max_memory_reserved() / 2 ** 20)
    return model_ms, data_ms, mem, first_tokens


def time_pair(run, lidar, camera, torch, frames, warmup, passes):
    """Both detectors started together on the one GPU, one thread each; wall time until both have finished."""
    (lm, ll), (cm, cl) = lidar, camera
    pair_ms = [[] for _ in range(passes)]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    def step(model, data):
        with torch.no_grad():
            model.test_step(data)

    for p in range(passes):
        for i, (dl_, dc_) in enumerate(zip(ll, cl)):
            if i >= warmup + frames:
                break
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            th = [threading.Thread(target=step, args=(lm, dl_)), threading.Thread(target=step, args=(cm, dc_))]
            for t in th:
                t.start()
            for t in th:
                t.join()
            torch.cuda.synchronize()
            if i >= warmup:
                pair_ms[p].append((time.perf_counter() - t0) * 1e3)
        run.log(f"pair: pass {p + 1}/{passes}, {len(pair_ms[p])} keyframes, median {statistics.median(pair_ms[p]):.1f} ms")
    mem = dict(peak_allocated_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
               peak_reserved_mb=torch.cuda.max_memory_reserved() / 2 ** 20)
    return pair_ms, mem


def time_fusion(run, dataroot, fused_dir, frames, passes, blend_a=0.1):
    """CPU cost of the fusion step per keyframe, on the existing LiDAR and camera detections."""
    import fuse
    from common import ego_pose_of_sample, load_nusc, load_results, radar_points_global, sample_has_files
    nusc = load_nusc(dataroot)
    lidar, _ = load_results(os.path.join(fused_dir, "L.json"))
    camera, _ = load_results(os.path.join(fused_dir, "C.json"))
    tokens = [t for t in lidar if t in camera and sample_has_files(nusc, nusc.get("sample", t))][:frames]
    if not tokens:
        raise RuntimeError("no keyframe with detections and radar files on disk")
    keys = ["radar_read", "radar_attach_lidar", "radar_attach_camera", "merge", "velocity_blend", "rescore"]
    out = {k: [[] for _ in range(passes)] for k in keys}
    counts = []
    # a re-scorer of the same form as the pipeline's, fitted once on these frames (its fit is not timed)
    dets = {"lidar": {t: lidar[t] for t in tokens}, "camera": {t: camera[t] for t in tokens}}
    boxes, X, y = fuse.build_rows(nusc, tokens, dets, with_gt=True)
    clf, cols = fuse.fit_rescorer(X, y, use_radar=True)
    by_tok = {}
    for b, x in zip(boxes, X):
        by_tok.setdefault(b["_token"], []).append(x)
    for p in range(passes):
        for tok in tokens:
            t0 = time.perf_counter()
            radar = radar_points_global(nusc, tok)
            t1 = time.perf_counter()
            lb = [dict(b, _modality="lidar", _token=tok) for b in lidar[tok]]
            cb = [dict(b, _modality="camera", _token=tok) for b in camera[tok]]
            t2 = time.perf_counter()
            for b in lb:
                b["_radar_n"], _, b["_radar_v"] = fuse.radar_features(b, radar)
            t3 = time.perf_counter()
            for b in cb:
                b["_radar_n"], _, b["_radar_v"] = fuse.radar_features(b, radar)
            t4 = time.perf_counter()
            merged = fuse.nms_center(sorted(lb + cb, key=lambda b: -b["detection_score"]), mode="lidar-primary")
            t5 = time.perf_counter()
            for b in merged:
                if b["_radar_n"] > 0:
                    if b["_modality"] == "camera":
                        b["velocity"] = [float(b["_radar_v"][0]), float(b["_radar_v"][1])]
                    else:
                        v = (1 - blend_a) * np.array(b["velocity"]) + blend_a * b["_radar_v"]
                        b["velocity"] = [float(v[0]), float(v[1])]
            t6 = time.perf_counter()
            clf.predict_proba(np.array(by_tok[tok])[:, cols])
            t7 = time.perf_counter()
            for k, dt in zip(keys, (t1 - t0, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6)):
                out[k][p].append(dt * 1e3)
            if p == 0:
                counts.append(dict(token=tok, lidar_boxes=len(lb), camera_boxes=len(cb), merged_boxes=len(merged),
                                   radar_returns=int(radar.shape[0])))
        run.log(f"fusion: pass {p + 1}/{passes}, {len(tokens)} keyframes")
    return out, counts, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--notebook", default="colab/step2_cost.ipynb")
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--mmdet3d", default="/content/mmdetection3d")
    ap.add_argument("--lidar-cfg", required=True)
    ap.add_argument("--lidar-ckpt", required=True)
    ap.add_argument("--cam-cfg", required=True)
    ap.add_argument("--cam-ckpt", required=True)
    ap.add_argument("--checkpoint-addresses", default="{}", help="JSON: checkpoint file name -> public address")
    ap.add_argument("--fused", required=True, help="folder with L.json and C.json of the same blob (fusion timing)")
    ap.add_argument("--blob", type=int, default=1)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pipeline-frames", type=int, default=100, help="keyframes on which the data pipeline is timed without read-ahead")
    args = ap.parse_args()

    settings = dict(frames=args.frames, warmup=args.warmup, passes=args.passes, loader_workers=args.workers,
                    lidar_config=os.path.basename(args.lidar_cfg), camera_config=os.path.basename(args.cam_cfg),
                    camera_batch="the six images of one keyframe", lidar_batch=1, precision="fp32, PyTorch, no TensorRT",
                    timed="model.test_step between two torch.cuda.synchronize calls", blend_weight=0.1,
                    pipeline_frames=args.pipeline_frames)
    run = Run(args.run_root, step=2, slug="cost", gap="Gap 3; D5b; F12",
              description="Latency, peak GPU memory and parameter counts of the LiDAR and camera detectors alone and "
                          "together on one GPU, and CPU cost of the fusion step, per keyframe.",
              notebook=args.notebook, repo_dir=REPO, settings=settings, seeds={}, blobs=[args.blob], run_id=args.run_id)
    try:
        os.chdir(args.mmdet3d)
        sys.path.insert(0, args.mmdet3d)
        addresses = json.loads(args.checkpoint_addresses)
        for ck in (args.lidar_ckpt, args.cam_ckpt):
            run.add_checkpoint(os.path.basename(ck), ck, addresses.get(os.path.basename(ck)))
        import torch
        run.set("gpu", dict(name=torch.cuda.get_device_name(0),
                            memory_mb=torch.cuda.get_device_properties(0).total_memory / 2 ** 20,
                            torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                            cudnn_benchmark=torch.backends.cudnn.benchmark))
        rows, raw, memory = [], {}, []

        lm, ll, lparams, _ = build(args.lidar_cfg, args.lidar_ckpt, args.dataroot, 1, args.workers)
        l_ms, l_data, l_mem, l_tok = time_model(run, "LiDAR", lm, ll, torch, args.frames, args.warmup, args.passes)
        memory.append(dict(what="LiDAR detector alone", parameters=lparams, **l_mem))
        lidar_dataset = ll.dataset
        del lm
        torch.cuda.empty_cache()

        cm, cl, cparams, _ = build(args.cam_cfg, args.cam_ckpt, args.dataroot, 6, args.workers)
        c_ms, c_data, c_mem, c_tok = time_model(run, "camera", cm, cl, torch, args.frames, args.warmup, args.passes, per_keyframe=6)
        memory.append(dict(what="camera detector alone, six images per keyframe", parameters=cparams, **c_mem))
        one_keyframe = all(len(set(k)) == 1 and len(set(cams)) == 6 for k, cams in c_tok)
        same_frames = [k[0] for k, _ in l_tok] == [k[0] for k, _ in c_tok]
        run.log(f"camera batches hold the six views of one keyframe each: {one_keyframe}; "
                f"LiDAR and camera timed on the same keyframes: {same_frames}")
        timed = [k[0] for k, _ in l_tok][:args.pipeline_frames]
        l_pipe = time_pipeline(lidar_dataset, timed, 1)
        c_pipe = time_pipeline(cl.dataset, timed, 6)
        run.log(f"data pipeline, {len(timed)} keyframes, no read-ahead: LiDAR median {statistics.median(l_pipe):.1f} ms, "
                f"camera median {statistics.median(c_pipe):.1f} ms")

        lm, ll, _, _ = build(args.lidar_cfg, args.lidar_ckpt, args.dataroot, 1, args.workers)
        p_ms, p_mem = time_pair(run, (lm, ll), (cm, cl), torch, args.frames, args.warmup, args.passes)
        memory.append(dict(what="both detectors loaded and running together", parameters=lparams + cparams, **p_mem))
        del lm, cm
        torch.cuda.empty_cache()

        fused_ms, counts, f_tokens = time_fusion(run, args.dataroot, args.fused, args.frames, args.passes)

        flat = lambda passes_: [x for p in passes_ for x in p]
        gpu = run.manifest["gpu"]["name"]
        rows.append(stats_row("LiDAR detector (CenterPoint), model step", gpu, flat(l_ms)))
        rows.append(stats_row("camera detector (FCOS3D), model step, six images", gpu, flat(c_ms)))
        rows.append(stats_row("both detectors started together, model steps", gpu, flat(p_ms), "two threads, one GPU"))
        rows.append(stats_row("LiDAR data pipeline (read ten sweeps, CPU transforms)", "CPU, one process", l_pipe,
                              "no read-ahead; depends on the disk"))
        rows.append(stats_row("camera data pipeline (read six images, CPU transforms)", "CPU, one process", c_pipe,
                              "no read-ahead; depends on the disk"))
        names = {"radar_read": "radar: read and transform the five radar files",
                 "radar_attach_lidar": "radar: attach returns to the LiDAR boxes",
                 "radar_attach_camera": "radar: attach returns to the camera boxes",
                 "merge": "merge LiDAR and camera boxes", "velocity_blend": "blend radar velocity into the merged boxes",
                 "rescore": "logistic re-scoring of all boxes"}
        for k, label in names.items():
            rows.append(stats_row(label, "CPU, one Python thread", flat(fused_ms[k])))
        write_csv(os.path.join(run.summary, "latency_components.csv"), rows)
        write_csv(os.path.join(run.summary, "memory_and_parameters.csv"), memory)
        write_csv(os.path.join(run.raw, "fusion_box_counts.csv"), counts)

        # per-keyframe records, pass by pass
        per = []
        for p in range(args.passes):
            for i in range(len(l_ms[p])):
                per.append(dict(pass_=p, index=i, keyframe=l_tok[i][0][0] if i < len(l_tok) else "",
                                lidar_ms=l_ms[p][i], camera_ms=c_ms[p][i] if i < len(c_ms[p]) else "",
                                pair_ms=p_ms[p][i] if i < len(p_ms[p]) else "",
                                lidar_wait_for_batch_ms=l_data[p][i],
                                camera_wait_for_batch_ms=c_data[p][i] if i < len(c_data[p]) else ""))
        write_csv(os.path.join(run.raw, "detector_times_per_keyframe.csv"), per)
        fper = []
        for p in range(args.passes):
            for i, tok in enumerate(f_tokens):
                fper.append(dict(pass_=p, index=i, token=tok, **{k: fused_ms[k][p][i] for k in fused_ms}))
        write_csv(os.path.join(run.raw, "fusion_times_per_keyframe.csv"), fper)
        write_csv(os.path.join(run.raw, "pipeline_times_per_keyframe.csv"),
                  [dict(keyframe=k, lidar_pipeline_ms=a, camera_pipeline_ms=b) for k, a, b in zip(timed, l_pipe, c_pipe)])

        # totals per configuration, from the per-keyframe values where the frames line up
        L, C, Pm = np.array(flat(l_ms)), np.array(flat(c_ms)), np.array(flat(p_ms))
        n = min(len(L), len(C), len(Pm))
        L, C, Pm = L[:n], C[:n], Pm[:n]
        med = {k: statistics.median(flat(v)) for k, v in fused_ms.items()}
        radar_l = med["radar_read"] + med["radar_attach_lidar"]
        radar_c = med["radar_read"] + med["radar_attach_camera"]
        radar_lc = med["radar_read"] + med["radar_attach_lidar"] + med["radar_attach_camera"] + med["velocity_blend"]
        cfgs = []

        def add(config, values, fusion_ms, how):
            v = np.asarray(values, dtype=float) + fusion_ms
            cfgs.append(dict(configuration=config, total=how, median_ms=float(np.median(v)), p95_ms=pct(v, 95),
                             p99_ms=pct(v, 99), fusion_step_ms_included=fusion_ms, keyframes=len(v)))

        add("C", C, 0.0, "camera detector")
        add("C+Rv", C, radar_c, "camera detector + radar attach (median)")
        add("C+R", C, radar_c + med["rescore"], "camera detector + radar attach + re-scoring (medians)")
        add("L", L, 0.0, "LiDAR detector")
        add("L+Rv", L, radar_l, "LiDAR detector + radar attach (median)")
        add("L+R", L, radar_l + med["rescore"], "LiDAR detector + radar attach + re-scoring (medians)")
        for name, extra in (("L+C", med["merge"]), ("L+C+Rv", med["merge"] + radar_lc),
                            ("L+C+R", med["merge"] + radar_lc + med["rescore"])):
            add(name, L + C, extra, "sequential: LiDAR then camera, plus the fusion step (medians)")
            add(name, np.maximum(L, C), extra, "parallel bound: slower branch, plus the fusion step (medians)")
            add(name, Pm, extra, "measured: both detectors together on the one GPU, plus the fusion step (medians)")
        write_csv(os.path.join(run.summary, "latency_per_configuration.csv"), cfgs)
        run.set("checks", dict(camera_batches_hold_six_views_of_one_keyframe=one_keyframe, lidar_and_camera_on_same_keyframes=same_frames,
                               keyframes_timed=n, fusion_keyframes=len(f_tokens)))
        for r in rows[:3] + cfgs:
            run.log(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}))
        run.finish(outputs_drive=run.dir)
    except Exception as exc:
        import traceback
        run.log("FAILED: " + traceback.format_exc())
        run.finish(status="failed", notes=str(exc)[:300], outputs_drive=run.dir)
        raise


if __name__ == "__main__":
    main()
