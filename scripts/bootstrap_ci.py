"""Confidence intervals and paired tests for the nuScenes detection metrics, by bootstrap over scenes.

The devkit matches every predicted box to ground truth inside its own keyframe, so the
match of a box does not depend on which other scenes are evaluated. This script uses that
in two stages.

  match   For each results JSON and range slice, load predictions and ground truth with the
          devkit's own loaders and filters, repeat its greedy matching once, and store one
          compact table: per predicted box its class, keyframe, score and whether it is a
          true positive at each distance threshold, the five true-positive errors at the
          2 m threshold, and the ground-truth count per keyframe and class.

  boot    Resample scenes with replacement (a scene is a 20 s drive; its frames are not
          independent), rebuild every metric from the stored tables exactly as the devkit
          computes it on the resampled set, and report for each system an estimate with a
          95 % percentile interval, and for each pair of systems the difference on the same
          resampled scenes with its interval and a two-sided bootstrap p-value. p-values of
          the declared primary hypotheses are Holm-adjusted; all others are adjusted
          together by Benjamini-Hochberg.

The point estimates (every scene once) are checked against the devkit summaries saved by
evaluate.py; the largest difference is reported.

Usage:
  python scripts/bootstrap_ci.py match --dataroot data/nuscenes --results-root results --out runs/x/raw/matches
  python scripts/bootstrap_ci.py boot --matches runs/x/raw/matches --out runs/x --pilot results --B 5000 --seed 1
"""
import argparse
import csv
import gc
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

os.environ["MPLBACKEND"] = "Agg"   # no display here; Colab's inline backend is unknown to this environment

NAMES = ["car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian",
         "motorcycle", "bicycle", "traffic_cone", "barrier"]
CIDX = {n: i for i, n in enumerate(NAMES)}
DIST_THS = [0.5, 1.0, 2.0, 4.0]
TP_K = 2                       # index of the 2 m threshold, used for the true-positive errors
TP_METRICS = ["trans_err", "scale_err", "orient_err", "vel_err", "attr_err"]
MIN_RECALL, MIN_PRECISION, NELEM, AP_WEIGHT = 0.1, 0.1, 101, 5.0
FIRST = int(round(100 * MIN_RECALL)) + 1
REC = np.linspace(0, 1, NELEM)
# the devkit does not define these errors for these classes
UNDEFINED = {("traffic_cone", "attr_err"), ("traffic_cone", "vel_err"), ("traffic_cone", "orient_err"),
             ("barrier", "attr_err"), ("barrier", "vel_err")}
TP_MASK = np.array([[(n, m) in UNDEFINED for m in TP_METRICS] for n in NAMES])
MIN_GT_PRESENT = 20            # a class counts as present in a slice with at least this many boxes
FEW_SCENES = 10                # below this an interval is printed but flagged

DEFAULT_SLICES = [(0, 0), (30, 0)]
EXTRA_SLICES = {"fused": [(40, 0), (0, 30)], "fused_la": [(40, 0), (0, 30)]}
SKIP_FOLDERS = {"fused_lc", "fused_v1_trainfit", "fused_v2_jointlabels"}   # copies and superseded attempts
SKIP_FILES = {("fused_la", "L+C"), ("fused_la", "L+C+Rv")}                 # byte-identical copies of fused/


def slice_tag(mn, mx):
    return f"min{int(mn)}_max{int(mx)}"


# --------------------------------------------------------------------------------------
# stage 1: matching
# --------------------------------------------------------------------------------------
_G = {}


def _slim_tables(nusc, tokens):
    """Keep, of the sensor records, the poses and the annotations, only those of the given keyframes.

    After the ground truth is loaded the matching reads the tables for two things only: the vehicle's pose at a
    keyframe's LiDAR record (the distance of a box to the vehicle) and the annotations of a keyframe (the
    bicycle-rack filter). The records of everything else are most of the memory the tables take. The kept records
    are copied, so that the memory of the dropped ones can be returned whole."""
    copy = lambda r: json.loads(json.dumps(r))
    sd = [copy(nusc.get("sample_data", nusc.get("sample", t)["data"]["LIDAR_TOP"])) for t in tokens]
    ep = [copy(nusc.get("ego_pose", r["ego_pose_token"])) for r in sd]
    an = [copy(nusc.get("sample_annotation", a)) for t in tokens for a in nusc.get("sample", t)["anns"]]
    nusc.sample_data, nusc.ego_pose, nusc.sample_annotation = sd, ep, an
    for name, table in (("sample_data", sd), ("ego_pose", ep), ("sample_annotation", an)):
        nusc._token2ind[name] = {r["token"]: i for i, r in enumerate(table)}
    gc.collect()


def _match_init(dataroot, version, eval_set="val", gt_scenes_from=None):
    from nuscenes.eval.common.loaders import add_center_dist
    from nuscenes.eval.detection.data_classes import DetectionBox
    from nuscenes.nuscenes import NuScenes
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import load_gt_scenes, scenes_of_results
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    only = scenes_of_results(nusc, gt_scenes_from) if gt_scenes_from else None
    gt = add_center_dist(nusc, load_gt_scenes(nusc, eval_set, DetectionBox, only))
    names = sorted(s["name"] for s in nusc.scene)
    blob = {n: i // 85 + 1 for i, n in enumerate(names)}       # trainval blobs hold 85 consecutive scenes
    scene_of = {}
    for t in gt.sample_tokens:
        sc = nusc.get("scene", nusc.get("sample", t)["scene_token"])
        scene_of[t] = (sc["name"], sc["description"].lower(), blob[sc["name"]])
    _slim_tables(nusc, gt.sample_tokens)
    _G.update(nusc=nusc, gt=gt, scene_of=scene_of)


def _filtered(boxes, tokens, class_range):
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.common.loaders import filter_eval_boxes
    eb = EvalBoxes()
    for t in tokens:
        eb.add_boxes(t, list(boxes[t]))
    return filter_eval_boxes(_G["nusc"], eb, class_range, verbose=False)


def _errors(gt_box, pred_box, name):
    from nuscenes.eval.common.utils import attr_acc, center_distance, scale_iou, velocity_l2, yaw_diff
    period = np.pi if name == "barrier" else 2 * np.pi
    return [center_distance(gt_box, pred_box), 1 - scale_iou(gt_box, pred_box),
            yaw_diff(gt_box, pred_box, period=period), velocity_l2(gt_box, pred_box),
            1 - attr_acc(gt_box, pred_box)]


def _build_table(pr, gt, tokens):
    """The devkit's greedy matching, one keyframe at a time (matches never cross keyframes)."""
    cls_l, tok_l, conf_l, tp_l, m_idx, m_err = [], [], [], [], [], []
    npos = np.zeros((len(tokens), len(NAMES)), np.int32)
    n = 0
    for ti, t in enumerate(tokens):
        P, G = pr[t], gt[t]
        g_cls = np.array([CIDX[g.detection_name] for g in G], dtype=np.int64)
        for c in g_cls:
            npos[ti, c] += 1
        if not P:
            continue
        p_cls = np.array([CIDX[p.detection_name] for p in P], dtype=np.int64)
        p_conf = np.array([p.detection_score for p in P], dtype=np.float64)
        p_xy = np.array([p.translation[:2] for p in P], dtype=np.float64)
        g_xy = np.array([g.translation[:2] for g in G], dtype=np.float64).reshape(-1, 2)
        tp = np.zeros((len(P), len(DIST_THS)), dtype=bool)
        for c in np.unique(p_cls):
            gi = np.nonzero(g_cls == c)[0]
            if len(gi) == 0:
                continue
            pi = np.nonzero(p_cls == c)[0]
            order = sorted(pi.tolist(), key=lambda i: (p_conf[i], i), reverse=True)   # the devkit's order
            diff = p_xy[order][:, None, :] - g_xy[gi][None, :, :]
            D = np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2)
            for k, th in enumerate(DIST_THS):
                taken = np.zeros(len(gi), dtype=bool)
                for r, i in enumerate(order):
                    d = np.where(taken, np.inf, D[r])
                    j = int(np.argmin(d))
                    if d[j] < th:
                        taken[j] = True
                        tp[i, k] = True
                        if k == TP_K:
                            m_idx.append(n + i)
                            m_err.append(_errors(G[gi[j]], P[i], NAMES[c]))
        cls_l.append(p_cls)
        tok_l.append(np.full(len(P), ti, dtype=np.int32))
        conf_l.append(p_conf)
        tp_l.append(tp)
        n += len(P)
    cat = lambda parts, dt, shape: np.concatenate(parts).astype(dt) if parts else np.zeros(shape, dt)
    order = np.argsort(np.array(m_idx, dtype=np.int64), kind="stable") if m_idx else np.zeros(0, np.int64)
    return dict(cls=cat(cls_l, np.int8, 0), tok=cat(tok_l, np.int32, 0), conf=cat(conf_l, np.float64, 0),
                tp=cat(tp_l, bool, (0, len(DIST_THS))),
                m_idx=np.array(m_idx, dtype=np.int64)[order],
                m_err=np.array(m_err, dtype=np.float64).reshape(-1, len(TP_METRICS))[order], npos=npos)


def _match_one(job):
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.common.loaders import add_center_dist, load_prediction
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.data_classes import DetectionBox
    path, folder, cfg_name, slices, out_dir = job
    todo = [(mn, mx) for mn, mx in slices
            if not os.path.exists(os.path.join(out_dir, f"{folder}__{cfg_name}__{slice_tag(mn, mx)}.npz"))]
    if not todo:
        return f"{folder}/{cfg_name}: already matched"
    t0 = time.time()
    cfg = config_factory("detection_cvpr_2019")
    assert list(cfg.class_names) == NAMES and list(cfg.dist_ths) == DIST_THS and cfg.dist_th_tp == DIST_THS[TP_K]
    assert (cfg.min_recall, cfg.min_precision, cfg.mean_ap_weight) == (MIN_RECALL, MIN_PRECISION, AP_WEIGHT)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    pred, _ = load_prediction(path, cfg.max_boxes_per_sample, DetectionBox, verbose=False)
    gt_all, scene_of = _G["gt"], _G["scene_of"]
    tokens = [t for t in pred.sample_tokens if t in scene_of]
    pr0 = EvalBoxes()
    for t in tokens:
        pr0.add_boxes(t, pred[t])
    pr0 = add_center_dist(_G["nusc"], pr0)
    for mn, mx in todo:
        class_range = {k: (min(v, mx) if mx else v) for k, v in cfg.class_range.items()}
        pr, gt = _filtered(pr0, tokens, class_range), _filtered(gt_all, tokens, class_range)
        if mn > 0:
            for boxes in (pr, gt):
                for t in tokens:
                    boxes.boxes[t] = [b for b in boxes[t] if b.ego_dist >= mn]
        tab = _build_table(pr, gt, tokens)
        meta = dict(folder=folder, config=cfg_name, min_range=mn, max_range=mx, source_sha256=digest,
                    source_bytes=os.path.getsize(path), frames=len(tokens), boxes=int(len(tab["conf"])))
        out = os.path.join(out_dir, f"{folder}__{cfg_name}__{slice_tag(mn, mx)}.npz")
        np.savez_compressed(out + ".part.npz", tokens=np.array(tokens),
                            scene=np.array([scene_of[t][0] for t in tokens]),
                            desc=np.array([scene_of[t][1] for t in tokens]),
                            blob=np.array([scene_of[t][2] for t in tokens], dtype=np.int16),
                            meta=np.array(json.dumps(meta)), **tab)
        os.replace(out + ".part.npz", out)
    return f"{folder}/{cfg_name}: {len(tokens)} frames, {len(todo)} slices, {time.time() - t0:.0f} s"


def cmd_match(args):
    jobs = []
    for folder in sorted(os.listdir(args.results_root)):
        full = os.path.join(args.results_root, folder)
        if not (folder.startswith("fused") and os.path.isdir(full)) or folder in SKIP_FOLDERS:
            continue
        if args.only and folder not in args.only:
            continue
        for path in sorted(glob.glob(os.path.join(full, "*.json"))):
            cfg_name = os.path.splitext(os.path.basename(path))[0]
            if (folder, cfg_name) in SKIP_FILES:
                continue
            jobs.append((path, folder, cfg_name, DEFAULT_SLICES + EXTRA_SLICES.get(folder, []), args.out))
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(jobs)} result files to match", flush=True)
    _match_init(args.dataroot, args.version, args.eval_set,     # loaded once; forked workers share it
                jobs[0][0] if args.gt_scenes_from_results and jobs else None)
    if args.workers > 1:
        # the tables are kept out of the workers' garbage collections: a collection in a worker would otherwise write to
        # every object of the tables and so copy them, once per worker
        gc.collect()
        gc.freeze()
        with mp.get_context("fork").Pool(args.workers, maxtasksperchild=4) as pool:
            for msg in pool.imap_unordered(_match_one, jobs):
                print(msg, flush=True)
    else:
        for job in jobs:
            print(_match_one(job), flush=True)


# --------------------------------------------------------------------------------------
# stage 2: metrics from match tables, with scene weights
# --------------------------------------------------------------------------------------
def cummean(x):
    if np.isnan(x).all():
        return np.ones(len(x))
    s = np.nancumsum(x.astype(float))
    c = np.cumsum(~np.isnan(x))
    return np.divide(s, c, out=np.zeros_like(s), where=c != 0)


class System:
    """One configuration over a population of scenes, ready for reweighting by scene."""

    def __init__(self, parts, scene_index):
        """parts: list of (table dict, set of blob numbers or None); scene_index: scene name -> row."""
        S, C = len(scene_index), len(NAMES)
        self.npos = np.zeros((S, C), dtype=np.int64)
        self.frames = np.zeros(S, dtype=np.int64)
        cls, scn, conf, tp, err, gix = [], [], [], [], [], []
        offset = 0
        for tab, blobs in parts:
            tok_scene = np.array([scene_index.get(s, -1) for s in tab["scene"]], dtype=np.int64)
            if blobs is not None:
                tok_scene[~np.isin(tab["blob"], list(blobs))] = -1
            keep_tok = tok_scene >= 0
            np.add.at(self.npos, tok_scene[keep_tok], tab["npos"][keep_tok])
            np.add.at(self.frames, tok_scene[keep_tok], 1)
            e = np.full((len(tab["conf"]), len(TP_METRICS)), np.nan)
            e[tab["m_idx"]] = tab["m_err"]
            keep = keep_tok[tab["tok"]]
            cls.append(tab["cls"][keep]); scn.append(tok_scene[tab["tok"]][keep]); conf.append(tab["conf"][keep])
            tp.append(tab["tp"][keep]); err.append(e[keep]); gix.append(offset + np.nonzero(keep)[0])
            offset += len(tab["conf"])
        cls, scn, conf = np.concatenate(cls), np.concatenate(scn), np.concatenate(conf)
        tp, err, gix = np.concatenate(tp), np.concatenate(err), np.concatenate(gix)
        self.c = []
        for c in range(C):
            sel = np.nonzero(cls == c)[0]
            order = sel[np.lexsort((gix[sel], conf[sel]))[::-1]]        # score, then index, descending
            t = tp[order]
            merr = err[order][t[:, TP_K]]
            pos = [np.nonzero(t[:, k])[0] for k in range(len(DIST_THS))]
            self.c.append(dict(scene=scn[order], conf=conf[order], tp=[t[:, k] for k in range(len(DIST_THS))],
                               merr=merr, pos=pos, mconf=conf[order][pos[TP_K]], mok=~np.isnan(merr),
                               merr0=np.nan_to_num(merr, nan=0.0)))
        self._ones = np.ones(S, dtype=np.int64)

    def metrics(self, w=None):
        """Per-class AP at each threshold and the five true-positive errors, as the devkit computes
        them on the scenes repeated w times (w=None: every scene once). Also the ground-truth counts.

        Same result as metrics_reference, without building the repeated arrays: a box of a scene
        drawn r times stands for r adjacent identical entries of the devkit's sorted list, so the
        cumulative counts are weighted sums, and the devkit's two interpolations (precision and score
        over recall; error over score) are evaluated in closed form at the 101 recall levels."""
        if w is None:
            w = self._ones
        C = len(NAMES)
        ap, tpm = np.zeros((C, len(DIST_THS))), np.ones((C, len(TP_METRICS)))
        npos_all = (w[:, None] * self.npos).sum(0)
        for c in range(C):
            d = self.c[c]
            npos = float(npos_all[c])
            if npos == 0 or len(d["conf"]) == 0:
                continue
            rep = w[d["scene"]]
            Wc = np.cumsum(rep)                      # entries of the repeated list up to each box
            if Wc[-1] == 0:
                continue
            mq = np.floor(REC * npos)                # largest count m with m / npos <= recall level
            mq += ((mq + 1) / npos <= REC)
            mq -= (mq / npos > REC)
            for k in range(len(DIST_THS)):
                pos = d["pos"][k]
                if len(pos) == 0:
                    continue
                wk = rep[pos]
                Tk = np.cumsum(wk)                   # true positives of the repeated list up to each TP box
                Ttot = Tk[-1]
                if Ttot == 0:
                    continue
                inside = mq < Ttot
                m = mq[inside]
                u = np.searchsorted(Tk, m + 1, side="left")      # the TP box that holds true positive m + 1
                e = pos[u]
                Fe = (Wc[e] - Tk[u]).astype(float)               # false positives before it
                x, xj, xj1 = REC[inside], m / npos, (m + 1) / npos
                den = m + Fe
                first = den == 0                                  # nothing precedes the first true positive
                with np.errstate(divide="ignore", invalid="ignore"):
                    pj = np.where(first, 1.0, m / np.where(first, 1.0, den))
                    pj1 = (m + 1) / (m + 1 + Fe)
                    val = np.where(first, 1.0, pj + (pj1 - pj) / (xj1 - xj) * (x - xj))
                prec = np.zeros(NELEM)
                prec[inside] = val
                at_end = (~inside) & (Ttot / npos == REC)         # a recall level equal to the final recall
                prec[at_end] = Ttot / float(Wc[-1])
                ap[c, k] = float(np.mean(np.clip(prec[FIRST:] - MIN_PRECISION, 0, None))) / (1.0 - MIN_PRECISION)
                if k != TP_K:
                    continue
                conf = d["conf"]
                cj1 = conf[e]
                copies_before = m - (Tk[u] - wk[u])               # copies of that box already counted
                prev = np.searchsorted(Wc, np.maximum(Wc[e] - rep[e], 1), side="left")   # last drawn box before it
                cj = np.where(copies_before >= 1, cj1, conf[prev])
                conf_i = np.zeros(NELEM)
                conf_i[inside] = np.where(first, cj1, cj + (cj1 - cj) / (xj1 - xj) * (x - xj))
                conf_i[at_end] = conf[np.searchsorted(Wc, Wc[-1], side="left")]
                nz = np.nonzero(conf_i)[0]
                last = nz[-1] if len(nz) else 0
                if last < FIRST:
                    continue
                v = conf_i[FIRST:last + 1]
                mconf = d["mconf"]
                idx = np.searchsorted(-mconf, -v, side="left")   # first TP box with score <= v
                Tb = np.where(idx > 0, Tk[np.maximum(idx - 1, 0)], 0)        # repeated TP entries before it
                has = Tb < Ttot
                us = np.searchsorted(Tk, np.minimum(Tb, Ttot - 1) + 1, side="left")   # first drawn TP box at or after it
                up = np.searchsorted(Tk, np.maximum(Tb, 1), side="left")               # last drawn TP box before it
                cu, cp = mconf[us], mconf[up]
                exact = (cu == v) | (Tb == 0)
                x0, ok = d["merr0"], d["mok"]                     # all five errors at once, one column each
                E, Cn = np.cumsum(wk[:, None] * x0, axis=0), np.cumsum(wk[:, None] * ok, axis=0)
                wus = wk[us][:, None]
                Eb, Cb = E[us] - wus * x0[us], Cn[us] - wus * ok[us]           # sums before the box
                E1, C1 = Eb + x0[us], Cb + ok[us]                              # after its first copy
                with np.errstate(divide="ignore", invalid="ignore"):
                    cm_prev = np.where(Cb > 0, Eb / np.where(Cb > 0, Cb, 1), 0.0)
                    cm_star = np.where(C1 > 0, E1 / np.where(C1 > 0, C1, 1), 0.0)
                    y = np.where(exact[:, None], cm_star,
                                 cm_star + (cm_prev - cm_star) / (cp - cu)[:, None] * (v - cu)[:, None])
                    y = np.where(has[:, None], y, E[-1] / np.where(Cn[-1] > 0, Cn[-1], 1))
                # a metric with no defined error at all: the devkit returns ones
                tpm[c] = np.where(Cn[-1] > 0, y.mean(axis=0), 1.0)
        tpm[TP_MASK] = np.nan
        return ap, tpm, npos_all

    def metrics_reference(self, w=None):
        """The same quantities by the devkit's own steps on explicitly repeated arrays (slow; used to
        check metrics)."""
        C = len(NAMES)
        ap, tpm = np.zeros((C, len(DIST_THS))), np.ones((C, len(TP_METRICS)))
        npos_all = self.npos.sum(0) if w is None else (w[:, None] * self.npos).sum(0)
        for c in range(C):
            d = self.c[c]
            npos = npos_all[c]
            if npos == 0 or len(d["conf"]) == 0:
                continue
            rep = None if w is None else w[d["scene"]]
            conf = d["conf"] if rep is None else np.repeat(d["conf"], rep)
            if len(conf) == 0:
                continue
            for k in range(len(DIST_THS)):
                t = d["tp"][k] if rep is None else np.repeat(d["tp"][k], rep)
                if not t.any():
                    continue
                tpc = np.cumsum(t).astype(float)
                fpc = np.cumsum(~t).astype(float)
                rec = tpc / float(npos)
                prec = np.interp(REC, rec, tpc / (fpc + tpc), right=0)
                ap[c, k] = float(np.mean(np.clip(prec[FIRST:] - MIN_PRECISION, 0, None))) / (1.0 - MIN_PRECISION)
                if k == TP_K:
                    conf_i = np.interp(REC, rec, conf, right=0)
                    nz = np.nonzero(conf_i)[0]
                    last = nz[-1] if len(nz) else 0
                    if last < FIRST:
                        continue
                    mconf = conf[t]
                    merr = d["merr"] if rep is None else np.repeat(d["merr"], rep[d["tp"][k]], axis=0)
                    for m in range(len(TP_METRICS)):
                        y = np.interp(conf_i[::-1], mconf[::-1], cummean(merr[:, m])[::-1])[::-1]
                        tpm[c, m] = float(np.mean(y[FIRST:last + 1]))
        tpm[TP_MASK] = np.nan
        return ap, tpm, npos_all


AGG = ["mAP", "NDS", "mATE", "mASE", "mAOE", "mAVE", "mAAE", "mAP_present", "mAVE_present", "mATE_present"]
VEL = TP_METRICS.index("vel_err")
KEYS = AGG + [f"AP_{n}" for n in NAMES] + [f"AVE_{n}" for n in NAMES]


def aggregate(ap, tpm, npos, present):
    """The devkit's means, plus means over the classes present in the slice (fixed set `present`;
    a present class that drew no ground truth in a resample is left out of that resample's mean)."""
    cls_ap = ap.mean(1)
    m_ap = cls_ap.mean()
    with np.errstate(invalid="ignore"):
        tp_err = np.nanmean(tpm, axis=0)
        nds = (AP_WEIGHT * m_ap + np.sum(np.maximum(1 - tp_err, 0))) / (AP_WEIGHT + len(TP_METRICS))
        here = present & (npos > 0)
        pv = here & ~TP_MASK[:, VEL]
        out = [m_ap, nds, tp_err[0], tp_err[1], tp_err[2], tp_err[3], tp_err[4],
               cls_ap[here].mean() if here.any() else np.nan,
               tpm[pv, VEL].mean() if pv.any() else np.nan,
               tpm[here, 0].mean() if here.any() else np.nan]
    return np.concatenate([out, cls_ap, tpm[:, VEL]])


_B = {}


def _boot_chunk(rows):
    systems, W, present = _B["systems"], _B["W"], _B["present"]
    out = np.empty((len(rows), len(systems), len(KEYS)))
    for a, b in enumerate(rows):
        for s, sysm in enumerate(systems):
            out[a, s] = aggregate(*sysm.metrics(W[b]), present)
    return rows, out


def bootstrap(systems, present, B, seed, workers):
    S = systems[0].npos.shape[0]
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(B)])
    _B.update(systems=systems, W=W, present=present)
    reps = np.empty((B, len(systems), len(KEYS)))
    chunks = [list(range(i, min(i + 25, B))) for i in range(0, B, 25)]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            for rows, out in pool.imap_unordered(_boot_chunk, chunks):
                reps[rows] = out
    else:
        for ch in chunks:
            rows, out = _boot_chunk(ch)
            reps[rows] = out
    return reps


def spread(x):
    x = x[~np.isnan(x)]
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def interval(x):
    x = x[~np.isnan(x)]
    return (np.nan, np.nan) if len(x) == 0 else tuple(np.quantile(x, [0.025, 0.975]))


def p_two_sided(d_hat, d_rep):
    """Bootstrap test of 'no difference': the resampled differences are centred on zero and
    compared with the observed one (Efron and Tibshirani 1993, ch. 16)."""
    d = d_rep[~np.isnan(d_rep)]
    if len(d) == 0 or np.isnan(d_hat):
        return np.nan
    return (1 + np.sum(np.abs(d - d_hat) >= abs(d_hat) - 1e-15)) / (len(d) + 1)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def benjamini_hochberg(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    adj = np.full(len(p), np.nan)
    idx = np.nonzero(ok)[0][np.argsort(p[ok])]
    m, running = len(idx), 1.0
    for rank in range(m, 0, -1):
        i = idx[rank - 1]
        running = min(running, p[i] * m / rank)
        adj[i] = running
    return adj


# --------------------------------------------------------------------------------------
# the plan: populations, systems, comparisons
# --------------------------------------------------------------------------------------
CONFIGS = ["C", "C+Rv", "C+R", "L", "L+Rv", "L+R", "L+C", "L+C+Rv", "L+C+Ra", "L+C+R"]
PAIRS = [("C+Rv", "C"), ("C+R", "C"), ("L+Rv", "L"), ("L+R", "L"), ("L+C", "L"), ("L+C", "C"),
         ("L+C+Rv", "L+C"), ("L+C+Ra", "L+C"), ("L+C+R", "L+C")]
POOLED_BLOBS = [1, 2, 3, 4, 5, 6, 8, 9, 10]      # blob 07 holds no validation scene
GROUPS = {   # blob 01 experiments: group -> (folder of the nine configurations, folder of L+C+Ra or None)
    "clean": ("fused", "fused_la"), "keep25": ("fused_keep25", "fused_keep25_la"),
    "sw1": ("fused_sw1", "fused_sw1_la"), "sw1_far": ("fused_sw1_far", "fused_sw1_far_la"),
    "weak": ("fused_weak", None), "sw1_weak": ("fused_sw1_weak", None), "sw1_far_weak": ("fused_sw1_far_weak", None),
}
DEGRADED = ["keep25", "sw1", "sw1_far"]
# declared primary hypotheses: population, range slice, pair, metric
PRIMARY = [("H1", "val_all", (30, 0), ("L+C+Rv", "L+C"), "mAVE_present"),
           ("H2", "val_night", (30, 0), ("L+C+Rv", "L+C"), "mAVE_present"),
           ("H3", "val_rain", (30, 0), ("L+C+Rv", "L+C"), "mAVE_present")]


def folder_of(blob, cfg):
    la = cfg == "L+C+Ra"
    if blob == 1:
        return "fused_la" if la else "fused"
    if blob == 10:
        return "fused_b1b10_la" if la else "fused_b1b10"
    return f"fused_blob{blob:02d}_la" if la else f"fused_blob{blob:02d}"


def build_plan(scene_info):
    """scene_info: scene name -> (description, blob). Returns a list of populations."""
    val = sorted(scene_info)
    rain = lambda s: "rain" in scene_info[s][0]
    night = lambda s: "night" in scene_info[s][0]
    subsets = {
        "val_all": val,
        "val_clear_day": [s for s in val if not rain(s) and not night(s)],
        "val_rain": [s for s in val if rain(s)],
        "val_day_rain": [s for s in val if rain(s) and not night(s)],
        "val_night": [s for s in val if night(s)],
        "val_night_dry": [s for s in val if night(s) and not rain(s)],
        "val_night_rain": [s for s in val if night(s) and rain(s)],
    }
    for b in POOLED_BLOBS:
        subsets[f"blob{b:02d}"] = [s for s in val if scene_info[s][1] == b]
    for b in (6, 9):
        subsets[f"blob{b:02d}_rain"] = [s for s in val if scene_info[s][1] == b and rain(s)]
        subsets[f"blob{b:02d}_not_rain"] = [s for s in val if scene_info[s][1] == b and not rain(s)]
    pops = []
    for name, scenes in subsets.items():
        blobs = sorted({scene_info[s][1] for s in scenes})
        for sl in DEFAULT_SLICES:
            systems = {cfg: [(folder_of(b, cfg), cfg, {b}) for b in blobs] for cfg in CONFIGS}
            pops.append(dict(name=name, slice=sl, scenes=scenes, systems=systems,
                             comparisons=[dict(kind="pair", a=a, b=b) for a, b in PAIRS]))
    b01 = subsets["blob01"]
    b1b10 = sorted(set(b01) | set(subsets["blob10"]))
    for sl in DEFAULT_SLICES:      # the day-and-night experiment: weights fitted on blobs 01 and 10 together
        systems = {cfg: [("fused_b1b10_la" if cfg == "L+C+Ra" else "fused_b1b10", cfg, None)] for cfg in CONFIGS}
        pops.append(dict(name="b1b10_all", slice=sl, scenes=b1b10, systems=systems,
                         comparisons=[dict(kind="pair", a=a, b=b) for a, b in PAIRS]))
    for sl in DEFAULT_SLICES:      # the degradation experiments on the daytime scenes of blob 01
        systems, comps = {}, []
        for g, (folder, la) in GROUPS.items():
            for cfg in CONFIGS:
                if cfg == "L+C+Ra" and la is None:
                    continue
                systems[f"{g}/{cfg}"] = [(la if cfg == "L+C+Ra" else folder, cfg, None)]
            for a, b in PAIRS:
                if f"{g}/{a}" in systems and g != "clean":
                    comps.append(dict(kind="pair", a=f"{g}/{a}", b=f"{g}/{b}"))
        for g in DEGRADED:
            for cfg in ("L", "L+C"):       # what the degradation itself costs
                comps.append(dict(kind="pair", a=f"{g}/{cfg}", b=f"clean/{cfg}"))
            for a in ("L+C+Rv", "L+C+Ra"):  # radar's gain under degradation minus its gain with clean LiDAR
                comps.append(dict(kind="did", a=f"{g}/{a}", b=f"{g}/L+C", c=f"clean/{a}", d="clean/L+C"))
        for g, base in (("weak", "clean"), ("sw1_weak", "sw1"), ("sw1_far_weak", "sw1_far")):
            for cfg in ("L+C", "L+C+Rv"):  # camera-heavier merge against the default merge
                comps.append(dict(kind="pair", a=f"{g}/{cfg}", b=f"{base}/{cfg}"))
        pops.append(dict(name="blob01_degradation", slice=sl, scenes=b01, systems=systems, comparisons=comps))
    for sl in EXTRA_SLICES["fused"]:   # near and far buckets of the daytime report
        systems = {cfg: [("fused_la" if cfg == "L+C+Ra" else "fused", cfg, None)] for cfg in CONFIGS}
        pops.append(dict(name="blob01", slice=sl, scenes=b01, systems=systems,
                         comparisons=[dict(kind="pair", a=a, b=b) for a, b in PAIRS]))
    return pops


def build_confirmation_plan(scene_info, name, folder):
    """The confirmation set: one population, every scene of the given result folder, the two range
    slices, the same paired comparisons. Only the declared hypothesis is primary."""
    scenes = sorted(scene_info)
    pops = []
    for sl in DEFAULT_SLICES:
        systems = {cfg: [(folder, cfg, None)] for cfg in CONFIGS}
        pops.append(dict(name=name, slice=sl, scenes=scenes, systems=systems,
                         comparisons=[dict(kind="pair", a=a, b=b) for a, b in PAIRS]))
    primary = [("H1", name, (30, 0), ("L+C+Rv", "L+C"), "mAVE_present")]
    return pops, primary


def build_file_plan(path, matches):
    """A plan read from a JSON file, for a study whose systems are not the ten radar configurations:
      {"populations": [{"name": ..., "slices": [[0, 0], [30, 0]],
                        "systems": {"<name>": {"folder": ..., "config": ..., "check": ["<summary path with {slice}>", "<key>"]}},
                        "comparisons": [{"kind": "pair", "a": ..., "b": ..., "group": ...}, ...]}]}
    A system whose result files are split over several folders (one per blob) is given as
      {"parts": [{"folder": ..., "config": ...}, ...]}
    and its match tables are joined in the order listed, which is the order in which the devkit would
    meet the keyframes in one file that holds them all. The scenes of a population are the scenes of
    its first system's match tables, or with "description_has": "<word>" those of them whose scene
    description holds the word. No hypothesis is primary: every comparison is exploratory."""
    plan = json.load(open(path))
    pops = []
    parts = lambda s: s.get("parts") or [dict(folder=s["folder"], config=s["config"])]
    for p in plan["populations"]:
        first = next(iter(p["systems"].values()))
        sl0 = tuple(p["slices"][0])
        scenes = {}
        for q in parts(first):
            z = np.load(os.path.join(matches, f"{q['folder']}__{q['config']}__{slice_tag(*sl0)}.npz"))
            scenes.update({str(s): str(d) for s, d in zip(z["scene"], z["desc"])})
        if p.get("description_has"):      # only the scenes whose description holds this word (night, rain)
            scenes = {s: d for s, d in scenes.items() if p["description_has"] in d}
        scenes = sorted(scenes)
        for sl in p["slices"]:
            pops.append(dict(name=p["name"], slice=tuple(sl), scenes=scenes,
                             systems={n: [(q["folder"], q["config"], None) for q in parts(s)] for n, s in p["systems"].items()},
                             comparisons=p["comparisons"],
                             checks={n: s["check"] for n, s in p["systems"].items() if s.get("check")}))
    return pops


# pilot devkit summaries to check the point estimates against: population -> (eval folder, slice keyword)
def pilot_summary_paths(pop, system):
    name, (mn, mx) = pop["name"], pop["slice"]
    if "checks" in pop:      # a plan read from a file names the summary and the key itself
        if system not in pop["checks"]:
            return [], system
        rel, key = pop["checks"][system]
        return [rel.format(slice=slice_tag(mn, mx))], key
    la = system.endswith("L+C+Ra")
    tag = slice_tag(mn, mx)
    if name.startswith("blob") and name[4:6].isdigit() and "degradation" not in name:
        b = int(name[4:6])
        kw = {"": "all", "_rain": "rain", "_not_rain": "not-rain"}[name[6:]]
        base = "eval" if b == 1 else ("eval_b1b10" if b == 10 else f"eval_blob{b:02d}")
        if b == 10:
            kw = "night"
        if b == 1 and (mn, mx) in EXTRA_SLICES["fused"]:
            return [f"eval_la/summary_{tag}_all.json", f"eval_lc/summary_{tag}_all.json"], system
        return [f"{base}{'_la' if la else ''}/summary_{tag}_{kw}.json"], system
    if name == "b1b10_all":
        return [f"eval_b1b10{'_la' if la else ''}/summary_{tag}_all.json"], system
    if name == "blob01_degradation":
        g, cfg = system.split("/")
        base = {"clean": "eval", "keep25": "eval_keep25", "sw1": "eval_sw1", "sw1_far": "eval_sw1_far",
                "weak": "eval_weak", "sw1_weak": "eval_sw1_weak", "sw1_far_weak": "eval_sw1_far_weak"}[g]
        return [f"{base}{'_la' if la else ''}/summary_{tag}_all.json"], cfg
    return [], system


def cmd_boot(args):
    tables = {}

    def table(folder, cfg, sl):
        key = (folder, cfg, sl)
        if key not in tables:
            path = os.path.join(args.matches, f"{folder}__{cfg}__{slice_tag(*sl)}.npz")
            z = np.load(path)
            tables[key] = {k: z[k] for k in z.files}
        return tables[key]

    # scene descriptions and blob numbers, from the tables themselves
    scene_info = {}
    pattern = (args.confirm_folder + "__L+C__min0_max0.npz") if args.confirm_folder else "*__L+C__min0_max0.npz"
    for path in sorted(glob.glob(os.path.join(args.matches, pattern))):
        z = np.load(path)
        for s, d, b in zip(z["scene"], z["desc"], z["blob"]):
            scene_info[str(s)] = (str(d), int(b))
    primary = PRIMARY
    if args.plan:
        pops, primary = build_file_plan(args.plan, args.matches), []
    elif args.confirm_folder:
        pops, primary = build_confirmation_plan(scene_info, args.confirm_name, args.confirm_folder)
    else:
        pops = build_plan(scene_info)
    if args.only:
        pops = [p for p in pops if p["name"] in args.only]
    os.makedirs(os.path.join(args.out, "summary"), exist_ok=True)
    rep_dir = os.path.join(args.out, "raw", "replicates")
    os.makedirs(rep_dir, exist_ok=True)

    pop_rows, sys_rows, cmp_rows, val_rows = [], [], [], []
    for pi, pop in enumerate(pops):
        t0 = time.time()
        sl, scenes = pop["slice"], pop["scenes"]
        pid = f"{pop['name']}__{slice_tag(*sl)}"
        scene_index = {s: i for i, s in enumerate(scenes)}
        names = [n for n in pop["systems"]
                 if all(os.path.exists(os.path.join(args.matches, f"{f}__{c}__{slice_tag(*sl)}.npz"))
                        for f, c, _ in pop["systems"][n])]
        missing = [n for n in pop["systems"] if n not in names]
        if not names or not scenes:
            print(f"{pid}: no match tables, skipped", flush=True)
            continue
        systems = [System([(table(f, c, sl), bl) for f, c, bl in pop["systems"][n]], scene_index) for n in names]
        ref = systems[0]
        for s in systems[1:]:
            assert np.array_equal(s.npos, ref.npos) and np.array_equal(s.frames, ref.frames), (pid, "ground truth differs between systems")
        gt_counts = ref.npos.sum(0)
        present = gt_counts >= MIN_GT_PRESENT
        point = np.stack([aggregate(*s.metrics(None), present) for s in systems])
        # the closed-form resampled metrics against the devkit's steps on explicitly repeated scenes
        chk_rng, chk_worst = np.random.default_rng([args.seed, 7, len(scenes)]), 0.0
        for _ in range(args.check_draws):
            w = np.bincount(chk_rng.integers(0, len(scenes), len(scenes)), minlength=len(scenes))
            for s in systems:
                (a1, t1, _), (a2, t2, _) = s.metrics(w), s.metrics_reference(w)
                assert np.array_equal(np.isnan(t1), np.isnan(t2)), (pid, "undefined errors differ")
                chk_worst = max(chk_worst, float(np.abs(a1 - a2).max()), float(np.nanmax(np.abs(t1 - t2))))
        # the resampling seed depends on the population's name, not on its place in the plan
        seed = [args.seed, int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16)]
        rep_path = os.path.join(rep_dir, pid + ".npz")
        saved = np.load(rep_path) if os.path.exists(rep_path) and not args.redo else None
        if saved is not None and list(saved["systems"]) == names and saved["reps"].shape[0] == args.B:
            reps = saved["reps"].astype(float)
        else:
            reps = bootstrap(systems, present, args.B, seed, args.workers)
            np.savez_compressed(rep_path + ".part.npz", reps=reps.astype(np.float32), systems=np.array(names),
                                keys=np.array(KEYS), seed=np.array(seed), scenes=np.array(scenes))
            os.replace(rep_path + ".part.npz", rep_path)
            reps = reps.astype(np.float32).astype(float)    # the saved precision, so a resumed run gives the same tables
        tables.clear()
        few = len(scenes) < FEW_SCENES
        pop_rows.append(dict(population=pop["name"], range=slice_tag(*sl), scenes=len(scenes), frames=int(ref.frames.sum()),
                             gt_boxes=int(gt_counts.sum()), **{f"gt_{n}": int(gt_counts[i]) for i, n in enumerate(NAMES)},
                             classes_present=" ".join(n for i, n in enumerate(NAMES) if present[i]),
                             few_scenes=few, B=reps.shape[0], seed=json.dumps(seed), systems_missing=" ".join(missing),
                             check_draws=args.check_draws, closed_form_vs_repeated_max_abs_diff=chk_worst))
        nk = reps.shape[2]
        for si, n in enumerate(names):
            for ki in range(nk):
                lo, hi = interval(reps[:, si, ki])
                sys_rows.append(dict(population=pop["name"], range=slice_tag(*sl), scenes=len(scenes), system=n,
                                     metric=KEYS[ki], estimate=point[si, ki], ci_low=lo, ci_high=hi,
                                     se=spread(reps[:, si, ki]), few_scenes=few))
            # check against the devkit summaries saved by the pilot
            paths, cfg = pilot_summary_paths(pop, n)
            for rel in paths:
                p = os.path.join(args.pilot, rel) if args.pilot else None
                if p and os.path.exists(p):
                    summ = json.load(open(p))
                    if cfg in summ:
                        r = summ[cfg]
                        for key, mine in (("mAP", point[si, 0]), ("NDS", point[si, 1]), ("mATE", point[si, 2]),
                                          ("mAOE", point[si, 4]), ("mAVE", point[si, 5])):
                            val_rows.append(dict(population=pop["name"], range=slice_tag(*sl), system=n, summary=rel,
                                                 metric=key, devkit=r[key], this_run=mine, abs_diff=abs(r[key] - mine),
                                                 frames_devkit=r["samples"], frames_this_run=int(ref.frames.sum())))
                        break
        idx = {n: i for i, n in enumerate(names)}
        for cmp in pop["comparisons"]:
            need = [cmp[k] for k in ("a", "b", "c", "d") if k in cmp]
            if any(n not in idx for n in need):
                continue
            for ki in range(nk):
                key = KEYS[ki]
                if cmp["kind"] == "pair":
                    a_hat, b_hat = point[idx[cmp["a"]], ki], point[idx[cmp["b"]], ki]
                    a_rep, b_rep = reps[:, idx[cmp["a"]], ki], reps[:, idx[cmp["b"]], ki]
                    d_hat, d_rep = a_hat - b_hat, a_rep - b_rep
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rel_hat = 100.0 * d_hat / b_hat if b_hat else np.nan
                        rel_rep = np.where(b_rep != 0, 100.0 * d_rep / b_rep, np.nan)
                    label, base = f"{cmp['a']} minus {cmp['b']}", b_hat
                else:
                    g = lambda k_: (point[idx[cmp[k_]], ki], reps[:, idx[cmp[k_]], ki])
                    (a, ar), (b, br), (c, cr), (d, dr) = g("a"), g("b"), g("c"), g("d")
                    d_hat, d_rep = (a - b) - (c - d), (ar - br) - (cr - dr)
                    rel_hat, rel_rep, base, a_hat = np.nan, np.full(len(d_rep), np.nan), np.nan, np.nan
                    label = f"({cmp['a']} minus {cmp['b']}) minus ({cmp['c']} minus {cmp['d']})"
                lo, hi = interval(d_rep)
                rlo, rhi = interval(rel_rep)
                cmp_rows.append(dict(population=pop["name"], range=slice_tag(*sl), scenes=len(scenes),
                                     frames=int(ref.frames.sum()), kind=cmp["kind"], comparison=label, metric=key,
                                     base=base, with_change=a_hat, diff=d_hat, ci_low=lo, ci_high=hi,
                                     rel_percent=rel_hat, rel_ci_low=rlo, rel_ci_high=rhi,
                                     p=p_two_sided(d_hat, d_rep),
                                     share_below_zero=float(np.mean(d_rep[~np.isnan(d_rep)] < 0)) if np.any(~np.isnan(d_rep)) else np.nan,
                                     few_scenes=few, primary=""))
                if args.plan:
                    cmp_rows[-1]["group"] = cmp.get("group", "")
        print(f"[{pi + 1}/{len(pops)}] {pid}: {len(scenes)} scenes, {int(ref.frames.sum())} frames, "
              f"{len(names)} systems, B={reps.shape[0]}, closed form vs repeated {chk_worst:.1e}, {time.time() - t0:.0f} s", flush=True)

    # multiplicity: Holm over the declared primaries, Benjamini-Hochberg over everything else that is
    # reported as a headline metric (the per-class rows are descriptive and carry no adjusted p)
    headline = set(AGG)
    for row in cmp_rows:
        for tag, pname, sl, (a, b), metric in primary:
            if (row["population"], row["range"], row["comparison"], row["metric"]) == (pname, slice_tag(*sl), f"{a} minus {b}", metric):
                row["primary"] = tag
    prim = [r for r in cmp_rows if r["primary"]]
    for r, adj in zip(prim, holm([r["p"] for r in prim]) if prim else []):
        r["p_adjusted"], r["adjustment"] = adj, f"Holm, {len(prim)} primary hypotheses"
    rest = [r for r in cmp_rows if not r["primary"] and r["metric"] in headline]
    for r, adj in zip(rest, benjamini_hochberg([r["p"] for r in rest]) if rest else []):
        r["p_adjusted"], r["adjustment"] = adj, f"Benjamini-Hochberg, {len(rest)} exploratory comparisons"
    for r in cmp_rows:
        r.setdefault("p_adjusted", np.nan)
        r.setdefault("adjustment", "none (per-class row, descriptive)")

    def write(name, rows):
        if not rows:
            return
        with open(os.path.join(args.out, "summary", name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("wrote", name, len(rows), "rows", flush=True)

    write("populations.csv", pop_rows)
    write("systems.csv", sys_rows)
    write("comparisons.csv", cmp_rows)
    write("primary_hypotheses.csv", prim)
    write("check_against_devkit.csv", val_rows)
    if val_rows:
        worst = max(val_rows, key=lambda r: r["abs_diff"])
        frames_ok = all(r["frames_devkit"] == r["frames_this_run"] for r in val_rows)
        print(f"check against the devkit summaries: {len(val_rows)} values, largest absolute difference "
              f"{worst['abs_diff']:.2e} ({worst['population']} {worst['range']} {worst['system']} {worst['metric']}); "
              f"frame counts {'all equal' if frames_ok else 'DIFFER'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match")
    m.add_argument("--dataroot", required=True)
    m.add_argument("--version", default="v1.0-trainval")
    m.add_argument("--eval-set", default="val", help="official split whose ground truth is loaded (val, or train for blob 07)")
    m.add_argument("--results-root", required=True, help="folder that holds the fused* result folders")
    m.add_argument("--out", required=True)
    m.add_argument("--only", nargs="*", help="restrict to these fused folders")
    m.add_argument("--gt-scenes-from-results", action="store_true",
                   help="load ground truth only for the scenes of the first result file (same boxes, less memory)")
    m.add_argument("--workers", type=int, default=1)
    b = sub.add_parser("boot")
    b.add_argument("--matches", required=True)
    b.add_argument("--out", required=True, help="run folder; summary/ and raw/replicates/ are written inside")
    b.add_argument("--pilot", default=None, help="results folder with the devkit summaries to check against")
    b.add_argument("--B", type=int, default=5000)
    b.add_argument("--seed", type=int, default=20261206)
    b.add_argument("--workers", type=int, default=1)
    b.add_argument("--only", nargs="*", help="restrict to these populations")
    b.add_argument("--redo", action="store_true", help="recompute replicates that are already saved")
    b.add_argument("--confirm-folder", default=None,
                   help="confirmation mode: the one result folder that forms the confirmation set (H1 is the only primary)")
    b.add_argument("--confirm-name", default="blob07", help="name of the confirmation population")
    b.add_argument("--plan", default=None,
                   help="JSON file with the populations, systems and comparisons (see build_file_plan); replaces the built-in plan")
    b.add_argument("--check-draws", type=int, default=2,
                   help="resamples per population on which the closed-form metrics are compared with the devkit's steps")
    args = ap.parse_args()
    {"match": cmd_match, "boot": cmd_boot}[args.cmd](args)


if __name__ == "__main__":
    main()
