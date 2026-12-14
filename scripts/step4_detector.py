"""Step 4: the radar-only detector (docs/STEP4_PLAN.md), inside the MMDetection3D environment.

  infos   write the info files of the training and validation keyframes from the nuScenes tables
          (no LiDAR or camera file is read), and the class means used for the assumed height
  unit    test that the augmentation moves the velocity of a return as it moves the boxes
  train   train one seed; resumes from the last saved epoch of its folder
  infer   run a trained seed on a split and write a nuScenes-format results file, with the height
          and the vertical position of every box replaced by the class means

train and infer are called from the root of the MMDetection3D repository.
"""
import argparse
import glob
import json
import os
import pickle
import re
import shutil
import sys
import time

import numpy as np

os.environ["MPLBACKEND"] = "Agg"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BASE = "configs/centerpoint/centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py"
# label order of MMDetection3D's nuScenes info files
INFO_CLASSES = ("car", "truck", "trailer", "bus", "construction_vehicle", "bicycle", "motorcycle", "pedestrian",
                "traffic_cone", "barrier")
RANGE = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
PILLAR = [0.8, 0.8, 8.0]
GRID = 128
FEATURES = 8


# --------------------------------------------------------------------------------------------------
# info files
# --------------------------------------------------------------------------------------------------
def _matrix(rotation, translation):
    from pyquaternion import Quaternion
    m = np.eye(4)
    m[:3, :3] = Quaternion(rotation).rotation_matrix
    m[:3, 3] = translation
    return m


def cmd_infos(args):
    from nuscenes.eval.detection.utils import category_to_detection_name
    from nuscenes.utils import splits
    from pyquaternion import Quaternion
    from common import load_nusc
    nusc = load_nusc(args.dataroot, args.version)
    split_of = {n: "train" for n in splits.train}
    split_of.update({n: "val" for n in splits.val})
    lists = {"train": [], "val": []}
    targets = {"train": 0, "val": 0}
    boxes_all = {"train": 0, "val": 0}
    without = {"train": 0, "val": 0}
    no_bin = {"train": 0, "val": 0}
    z_sum, h_sum, n_cls = np.zeros(10), np.zeros(10), np.zeros(10)
    for sample in nusc.sample:
        scene = nusc.get("scene", sample["scene_token"])["name"]
        sp = split_of[scene]
        sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        name = os.path.basename(sd["filename"])
        if not os.path.exists(os.path.join(args.bins, name)):
            no_bin[sp] += 1
            continue
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        pose = nusc.get("ego_pose", sd["ego_pose_token"])
        _, boxes, _ = nusc.get_sample_data(sd["token"])              # boxes in the LiDAR frame, as the converter takes them
        to_lidar = np.linalg.inv(Quaternion(cs["rotation"]).rotation_matrix) @ np.linalg.inv(Quaternion(pose["rotation"]).rotation_matrix)
        inst = []
        for box, tok in zip(boxes, sample["anns"]):
            ann = nusc.get("sample_annotation", tok)
            det = category_to_detection_name(ann["category_name"])
            if det is None or ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:
                continue
            label = INFO_CLASSES.index(det)
            boxes_all[sp] += 1
            if sp == "train":
                z_sum[label] += box.center[2]
                h_sum[label] += box.wlh[2]
                n_cls[label] += 1
                if ann["num_radar_pts"] < 1:                         # not a target: no radar return on it
                    continue
            v = nusc.box_velocity(tok)
            vel = (to_lidar @ np.array([v[0], v[1], 0.0]))[:2] if not np.any(np.isnan(v[:2])) else np.array([np.nan, np.nan])
            inst.append(dict(bbox_3d=[*box.center, box.wlh[1], box.wlh[0], box.wlh[2], box.orientation.yaw_pitch_roll[0]],
                             bbox_label=label, bbox_label_3d=label, velocity=[float(vel[0]), float(vel[1])],
                             num_lidar_pts=ann["num_lidar_pts"], num_radar_pts=ann["num_radar_pts"], bbox_3d_isvalid=True))
        targets[sp] += len(inst)
        without[sp] += not inst
        lists[sp].append(dict(sample_idx=len(lists[sp]), token=sample["token"], timestamp=sample["timestamp"] / 1e6, scene=scene,
                              ego2global=_matrix(pose["rotation"], pose["translation"]).tolist(),
                              lidar_points=dict(num_pts_feats=FEATURES, lidar_path=name,
                                                lidar2ego=_matrix(cs["rotation"], cs["translation"]).tolist()),
                              lidar_sweeps=[], images={}, instances=inst))
    meta = dict(categories={k: i for i, k in enumerate(INFO_CLASSES)}, dataset="nuscenes", version=args.version, info_version="1.1")
    os.makedirs(args.out, exist_ok=True)
    files = {"train": lists["train"], "val": lists["val"]}
    names = sorted({d["scene"] for d in lists["train"]})
    sub = set(names[::max(1, len(names) // 30)][:30])                # a sample of training scenes, for the learning check
    files["trainsub"] = [dict(d, sample_idx=i) for i, d in enumerate(x for x in lists["train"] if x["scene"] in sub)]
    for k, data in files.items():
        with open(os.path.join(args.out, f"radar_infos_{k}.pkl"), "wb") as fh:
            pickle.dump(dict(metainfo=meta, data_list=data), fh)
    stats = {c: dict(z=float(z_sum[i] / n_cls[i]), h=float(h_sum[i] / n_cls[i]), boxes=int(n_cls[i])) for i, c in enumerate(INFO_CLASSES) if n_cls[i]}
    json.dump(stats, open(os.path.join(args.out, "class_means.json"), "w"), indent=1)
    out = dict(keyframes={k: len(v) for k, v in files.items()}, keyframes_without_radar_file=no_bin, boxes_evaluated=boxes_all,
               target_boxes=targets, keyframes_without_a_target=without, training_scenes_sampled=sorted(sub), class_means=stats)
    json.dump(out, open(os.path.join(args.out, "infos_summary.json"), "w"), indent=1)
    print("STEP4_INFOS " + json.dumps({k: v for k, v in out.items() if k not in ("class_means", "training_scenes_sampled")}), flush=True)


# --------------------------------------------------------------------------------------------------
# the augmentation test
# --------------------------------------------------------------------------------------------------
def cmd_unit(args):
    from step4_radar_mm import augment_arrays
    rng = np.random.default_rng(0)
    worst = dict(position=0.0, velocity=0.0, mmdet3d_boxes=None)
    try:
        import torch
        from mmdet3d.structures import LiDARInstance3DBoxes
    except ImportError:
        LiDARInstance3DBoxes = None
    cases = 0
    for _ in range(200):
        m = 12
        boxes = np.column_stack([rng.uniform(-50, 50, (m, 2)), rng.uniform(-2, 1, m), rng.uniform(0.5, 10, (m, 3)),
                                 rng.uniform(-np.pi, np.pi, m), rng.uniform(-15, 15, (m, 2))])
        # one return at the bottom centre of every box, moving with the box
        pts = np.column_stack([boxes[:, :3], rng.uniform(0, 30, m), boxes[:, 7:9], rng.uniform(0, 0.4, m), np.ones(m)])
        angle, scale = rng.uniform(-0.3925, 0.3925), rng.uniform(0.95, 1.05)
        fx, fy = bool(rng.integers(2)), bool(rng.integers(2))
        p, b = augment_arrays(pts, boxes, angle, scale, fx, fy)
        worst["position"] = max(worst["position"], float(np.abs(p[:, :3] - b[:, :3]).max()))
        worst["velocity"] = max(worst["velocity"], float(np.abs(p[:, 4:6] - b[:, 7:9]).max()))
        assert np.allclose(p[:, [3, 6, 7]], pts[:, [3, 6, 7]])                     # the other columns are untouched
        # heading and velocity of a box moving along its own axis stay aligned
        along = boxes.copy()
        along[:, 7:9] = 5.0 * np.column_stack([np.cos(boxes[:, 6]), np.sin(boxes[:, 6])])
        _, b2 = augment_arrays(pts, along, angle, scale, fx, fy)
        assert np.allclose(b2[:, 7:9], 5.0 * scale * np.column_stack([np.cos(b2[:, 6]), np.sin(b2[:, 6])]), atol=1e-9)
        if LiDARInstance3DBoxes is not None:                                       # MMDetection3D's own box operations
            ref = LiDARInstance3DBoxes(torch.tensor(boxes, dtype=torch.float64), box_dim=9)
            ref.rotate(angle)
            ref.scale(scale)
            if fx:
                ref.flip("horizontal")
            if fy:
                ref.flip("vertical")
            r = ref.tensor.numpy().copy()
            d = np.abs(r - b)
            d[:, 6] = np.abs((r[:, 6] - b[:, 6] + np.pi) % (2 * np.pi) - np.pi)
            worst["mmdet3d_boxes"] = max(worst["mmdet3d_boxes"] or 0.0, float(d.max()))
        cases += 1
    assert worst["position"] < 1e-9 and worst["velocity"] < 1e-9, worst
    out = dict(cases=cases, largest_difference_point_to_box_position=worst["position"],
               largest_difference_point_to_box_velocity=worst["velocity"],
               largest_difference_to_mmdet3d_box_operations=worst["mmdet3d_boxes"])
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)
    print("STEP4_UNIT " + json.dumps(out), flush=True)


# --------------------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------------------
def make_cfg(args, epochs=20):
    from mmengine.config import Config
    cfg = Config.fromfile(BASE)
    classes = list(cfg.class_names)
    m = cfg.model
    m.data_preprocessor.voxel_layer = dict(max_num_points=32, voxel_size=PILLAR, max_voxels=(20000, 20000), point_cloud_range=RANGE)
    w = 32 if args.half_width else 64
    m.pts_voxel_encoder.update(in_channels=FEATURES, feat_channels=[w], voxel_size=tuple(PILLAR), point_cloud_range=RANGE)
    m.pts_middle_encoder.update(in_channels=w, output_shape=(GRID, GRID))
    m.pts_backbone.update(in_channels=w, out_channels=[w, 2 * w, 4 * w], layer_strides=[1, 2, 2])
    m.pts_neck.update(in_channels=[w, 2 * w, 4 * w], out_channels=[2 * w, 2 * w, 2 * w], upsample_strides=[1, 2, 4])
    m.pts_bbox_head.in_channels = 6 * w
    m.pts_bbox_head.type = "RadarCenterHead"                         # the same head; its loss stays in single precision
    amp = not getattr(args, "no_amp", False)
    if amp:                                                           # half precision in the network (the T4 is about twice as fast with it)
        cfg.optim_wrapper.type = "AmpOptimWrapper"
        cfg.optim_wrapper.loss_scale = "dynamic"
    cfg.env_cfg.cudnn_benchmark = True                                # every input has the same shape
    cfg.custom_hooks = list(cfg.get("custom_hooks") or []) + [dict(type="RadarTrainHook")]
    m.pts_bbox_head.bbox_coder.update(out_size_factor=1, voxel_size=PILLAR[:2], score_threshold=args.score, pc_range=RANGE[:2])
    m.train_cfg.pts.update(grid_size=[GRID, GRID, 1], voxel_size=PILLAR, out_size_factor=1, point_cloud_range=RANGE)
    m.test_cfg.pts.update(out_size_factor=1, voxel_size=PILLAR[:2], score_threshold=args.score, pc_range=RANGE[:2], nms_type="circle")
    load = dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=FEATURES, use_dim=FEATURES, backend_args=None)
    train_pipeline = [
        load,
        dict(type="LoadAnnotations3D", with_bbox_3d=True, with_label_3d=True),
        dict(type="RadarAugment", rot_range=(-0.3925, 0.3925), scale_range=(0.95, 1.05), flip_x=0.5, flip_y=0.5),
        dict(type="PointsRangeFilter", point_cloud_range=RANGE),
        dict(type="RadarKeepOne"),
        dict(type="ObjectRangeFilter", point_cloud_range=RANGE),
        dict(type="ObjectNameFilter", classes=classes),
        dict(type="PointShuffle"),
        dict(type="Pack3DDetInputs", keys=["points", "gt_bboxes_3d", "gt_labels_3d"]),
    ]
    test_pipeline = [load, dict(type="PointsRangeFilter", point_cloud_range=RANGE), dict(type="RadarKeepOne"),
                     dict(type="Pack3DDetInputs", keys=["points"])]

    def dataset(split, pipeline, test):
        d = dict(type="NuScenesDataset", data_root=args.bins, ann_file=os.path.join(args.infos, f"radar_infos_{split}.pkl"),
                 pipeline=pipeline, metainfo=dict(classes=classes), modality=dict(use_lidar=True, use_camera=False),
                 test_mode=test, data_prefix=dict(pts="", img="", sweeps=""), use_valid_flag=True, box_type_3d="LiDAR", backend_args=None)
        if args.frames:
            d["indices"] = int(args.frames)
        return d

    cfg.train_dataloader = dict(batch_size=args.batch, num_workers=args.workers, persistent_workers=args.workers > 0,
                                sampler=dict(type="DefaultSampler", shuffle=True), dataset=dataset("train", train_pipeline, False))
    split = getattr(args, "split", "val")
    cfg.test_dataloader = dict(batch_size=4, num_workers=args.workers, persistent_workers=False, drop_last=False,
                               sampler=dict(type="DefaultSampler", shuffle=False), dataset=dataset(split, test_pipeline, True))
    cfg.test_evaluator = dict(type="NuScenesMetric", data_root=args.bins, ann_file=os.path.join(args.infos, f"radar_infos_{split}.pkl"),
                              metric="bbox", backend_args=None)
    cfg.test_cfg = dict()
    cfg.val_dataloader = cfg.val_evaluator = cfg.val_cfg = None      # no validation keyframe is read during training
    up = max(1, round(0.4 * epochs))
    lr = cfg.optim_wrapper.optimizer.lr
    cfg.param_scheduler = [
        dict(type="CosineAnnealingLR", T_max=up, eta_min=lr * 10, begin=0, end=up, by_epoch=True, convert_to_iter_based=True),
        dict(type="CosineAnnealingLR", T_max=epochs - up, eta_min=lr * 1e-4, begin=up, end=epochs, by_epoch=True, convert_to_iter_based=True),
        dict(type="CosineAnnealingMomentum", T_max=up, eta_min=0.85 / 0.95, begin=0, end=up, by_epoch=True, convert_to_iter_based=True),
        dict(type="CosineAnnealingMomentum", T_max=epochs - up, eta_min=1, begin=up, end=epochs, by_epoch=True, convert_to_iter_based=True),
    ]
    if epochs == up:                                                 # a one-epoch run (timing) has only the rising phase
        cfg.param_scheduler = [s for s in cfg.param_scheduler if s["begin"] == 0]
    cfg.train_cfg = dict(by_epoch=True, max_epochs=epochs, val_interval=epochs + 1)
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=1, max_keep_ckpts=2)
    cfg.default_hooks.logger = dict(type="LoggerHook", interval=50)
    cfg.randomness = dict(seed=args.seed)
    cfg.launcher = "none"
    imports = list((cfg.get("custom_imports") or {}).get("imports", []))
    cfg.custom_imports = dict(imports=imports + ["step4_radar_mm"], allow_failed_imports=False)
    cfg.work_dir = args.work_dir
    return cfg


def scalars(work_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(work_dir, "*", "vis_data", "scalars.json"))):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "loss" in r and "step" in r:
                rows.append(r)
    rows.sort(key=lambda r: r.get("step", r.get("iter", 0)))
    return rows


def cmd_train(args):
    import torch
    from mmengine.runner import Runner
    cfg = make_cfg(args, args.epochs)
    cfg.resume = True                                                 # from the last saved epoch of the folder, if there is one
    os.makedirs(args.work_dir, exist_ok=True)
    cfg.dump(os.path.join(args.work_dir, "config_used.py"))
    import step4_radar_mm                                             # registers the two transforms in this process
    assert step4_radar_mm.TRANSFORMS is not None, "MMDetection3D could not be imported"
    runner = Runner.from_cfg(cfg)
    params = int(sum(p.numel() for p in runner.model.parameters()))
    start_epoch = 0                                                   # the epoch of the folder's last checkpoint: training resumes after it
    pointer = os.path.join(args.work_dir, "last_checkpoint")
    if os.path.exists(pointer):
        found = re.search(r"epoch_(\d+)\.pth", open(pointer).read())
        start_epoch = int(found.group(1)) if found else 0
    t0 = time.time()
    runner.train()
    seconds = time.time() - t0
    last = os.path.join(args.work_dir, f"epoch_{args.epochs}.pth")
    ck = torch.load(last, map_location="cpu")
    torch.save(dict(state_dict=ck["state_dict"], meta=dict(seed=args.seed, epochs=args.epochs)), args.out)
    rows = scalars(args.work_dir)
    loss = [r["loss"] for r in rows]
    k = max(1, len(loss) // 20)
    mem = [r["memory"] for r in rows if "memory" in r]
    its = [r["time"] for r in rows if "time" in r]
    info = dict(seed=args.seed, epochs=args.epochs, started_at_epoch=start_epoch, batch=args.batch, half_width=bool(args.half_width),
                half_precision=not args.no_amp, heatmap_bias=float(runner.model.pts_bbox_head.task_heads[0].init_bias),
                seconds_per_iteration_logged_median=float(np.median(its)) if its else None,
                keyframes=len(runner.train_dataloader.dataset), iterations_per_epoch=len(runner.train_dataloader), parameters=params,
                seconds_this_call=round(seconds, 1), epochs_this_call=args.epochs - start_epoch,
                seconds_per_epoch=round(seconds / max(1, args.epochs - start_epoch), 1),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
                peak_gpu_memory_mb=float(max(mem)) if mem else None,
                loss_first=float(np.mean(loss[:k])) if loss else None, loss_last=float(np.mean(loss[-k:])) if loss else None,
                loss_points_logged=len(loss), weights=os.path.basename(args.out))
    json.dump(info, open(os.path.splitext(args.out)[0] + ".train.json", "w"), indent=1)
    fin = lambda v: v if isinstance(v, (int, float)) and np.isfinite(v) else None
    info["logged_points_with_a_non_finite_gradient_norm"] = int(sum(1 for r in rows if "grad_norm" in r and fin(r["grad_norm"]) is None))
    info["loss_scale_last"] = fin(rows[-1].get("amp_scale")) if rows else None
    json.dump(info, open(os.path.splitext(args.out)[0] + ".train.json", "w"), indent=1)
    json.dump([dict(step=r.get("step"), epoch=r.get("epoch"), loss=r["loss"], lr=r.get("lr"), grad_norm=fin(r.get("grad_norm")),
                    loss_scale=fin(r.get("amp_scale")), seconds_per_iteration=r.get("time"),
                    **{k: r[k] for k in r if k.startswith("task")}) for r in rows],
              open(os.path.splitext(args.out)[0] + ".loss.json", "w"))
    print("STEP4_TRAIN " + json.dumps(info), flush=True)


def assumed_heights(results, infos, means):
    """Radar measures no elevation: the vertical position (in the LiDAR frame) and the height of every box
    are replaced by the class means of the training annotations."""
    by_token = {d["token"]: d for d in infos}
    for tok, boxes in results.items():
        d = by_token[tok]
        m = np.array(d["ego2global"]) @ np.array(d["lidar_points"]["lidar2ego"])
        inv = np.linalg.inv(m)
        for b in boxes:
            c = inv @ np.array([*b["translation"], 1.0])
            if b["detection_name"] not in means:                    # a class without a training annotation (tests on part of the data)
                continue
            c[2] = means[b["detection_name"]]["z"]
            b["translation"] = [float(x) for x in (m @ c)[:3]]
            b["size"] = [float(b["size"][0]), float(b["size"][1]), float(means[b["detection_name"]]["h"])]
    return results


def cmd_infer(args):
    from mmengine.runner import Runner
    cfg = make_cfg(args)
    prefix = os.path.join(args.work_dir, "format")
    shutil.rmtree(prefix, ignore_errors=True)
    cfg.test_evaluator.format_only = True
    cfg.test_evaluator.jsonfile_prefix = prefix
    cfg.load_from = args.ckpt
    cfg.train_dataloader = cfg.train_cfg = cfg.optim_wrapper = cfg.param_scheduler = None
    os.makedirs(args.work_dir, exist_ok=True)
    import step4_radar_mm                                             # registers the two transforms in this process
    assert step4_radar_mm.TRANSFORMS is not None, "MMDetection3D could not be imported"
    runner = Runner.from_cfg(cfg)
    t0 = time.time()
    runner.test()
    seconds = time.time() - t0
    found = glob.glob(os.path.join(prefix, "**", "results_nusc.json"), recursive=True)
    if not found:
        raise SystemExit("no results_nusc.json was written")
    d = json.load(open(found[0]))
    infos = pickle.load(open(os.path.join(args.infos, f"radar_infos_{args.split}.pkl"), "rb"))["data_list"]
    means = json.load(open(os.path.join(args.infos, "class_means.json")))
    d["results"] = assumed_heights(d["results"], infos, means)
    d["meta"] = dict(use_camera=False, use_lidar=False, use_radar=True, use_map=False, use_external=False)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".part", "w") as fh:
        json.dump(d, fh)
    os.replace(args.out + ".part", args.out)
    n = [len(v) for v in d["results"].values()]
    info = dict(split=args.split, checkpoint=os.path.basename(args.ckpt), seed=args.seed, keyframes=len(n), boxes=int(sum(n)),
                boxes_per_keyframe_median=float(np.median(n)), boxes_per_keyframe_max=int(max(n)), score_threshold=args.score,
                test_loop_seconds=round(seconds, 1), seconds_per_keyframe=round(seconds / max(1, len(n)), 4))
    json.dump(info, open(os.path.splitext(args.out)[0] + ".info.json", "w"), indent=1)
    print("STEP4_INFER " + json.dumps(info), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["infos", "unit", "train", "infer"])
    ap.add_argument("--dataroot", default="")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--bins", default="", help="folder with the radar input files (step4_radar_data.py bins)")
    ap.add_argument("--infos", default="", help="folder with the info files")
    ap.add_argument("--out", default="")
    ap.add_argument("--work-dir", default="/content/work/step4")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--frames", type=int, default=0, help="use only the first N keyframes of the info file (tests)")
    ap.add_argument("--score", type=float, default=0.01, help="lowest box score kept")
    ap.add_argument("--half-width", action="store_true", help="halve the backbone widths (budget rule of the plan)")
    ap.add_argument("--no-amp", action="store_true", help="train in single precision throughout")
    args = ap.parse_args()
    {"infos": cmd_infos, "unit": cmd_unit, "train": cmd_train, "infer": cmd_infer}[args.cmd](args)


if __name__ == "__main__":
    main()
