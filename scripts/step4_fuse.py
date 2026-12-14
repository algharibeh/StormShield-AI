"""Step 4: the two rules that merge the boxes of the LiDAR, camera and radar detectors
(docs/STEP4_PLAN.md, "The two merge rules"). Nothing in either rule is fitted.

priority   The late fusion's rule with radar third in line. LiDAR boxes are kept; a camera box is
           dropped when a LiDAR box of its class lies within 2.5 m, and camera boxes suppress each
           other within 1 m (the rule of fuse.nms_center, written here with arrays and checked
           against the files that function produced). A radar box within 2.5 m of a kept LiDAR box
           of its class is dropped. A radar box within 2.5 m of a kept camera box of its class is
           dropped, and the camera box takes the range and the velocity of the strongest such radar
           box (it keeps its bearing from the vehicle). Any other radar box is kept with its score;
           radar boxes suppress each other within 1 m.
wbf        Weighted boxes fusion (Solovyev et al., 2021) with clusters formed by centre distance on
           the ground plane (2 m) instead of 3D overlap. A cluster holds at most one box of each
           detector: each detector has already suppressed its own duplicates, and with this reading
           the fusion of a single detector returns its boxes.

Every function works on the boxes of one keyframe, given as nuScenes result dictionaries.
"""
import numpy as np

RADIUS = 2.5            # a box of a weaker sensor this close to a kept box of its class is a duplicate
SAME_SENSOR = 1.0       # boxes of one sensor suppress each other within this distance
WBF_RADIUS = 2.0
MAX_BOXES = 500         # the devkit's limit per keyframe
ORDER = ("lidar", "camera", "radar")
NAMES = ["car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "motorcycle", "bicycle", "traffic_cone", "barrier"]
CID = {n: i for i, n in enumerate(NAMES)}


def _arr(boxes):
    xy = np.array([b["translation"][:2] for b in boxes], dtype=float).reshape(-1, 2)
    cls = np.array([CID[b["detection_name"]] for b in boxes], dtype=np.int64)
    score = np.array([b["detection_score"] for b in boxes], dtype=float)
    return xy, cls, score


def _near(xy_a, cls_a, xy_b, cls_b):
    """Distances between boxes of the same class; infinite between classes."""
    d = np.sqrt(((xy_a[:, None, :] - xy_b[None, :, :]) ** 2).sum(-1))
    d[cls_a[:, None] != cls_b[None, :]] = np.inf
    return d


def _greedy(xy, cls, radius):
    """Boxes in order of priority: a box is kept when no kept box of its class lies within radius."""
    n = len(xy)
    keep, dead = np.zeros(n, bool), np.zeros(n, bool)
    if n:
        close = _near(xy, cls, xy, cls) < radius
        for i in range(n):
            if not dead[i]:
                keep[i] = True
                dead |= close[i]
    return keep


def _clean(b):
    return {k: v for k, v in b.items() if not k.startswith("_")}


def lidar_camera(lidar, camera):
    """The LiDAR-camera merge used so far, for one keyframe. Returns the kept boxes, strongest first,
    each tagged with the sensor it came from (key _modality)."""
    cam = sorted(camera, key=lambda b: -b["detection_score"])            # stable, as in fuse.py
    lxy, lcls, _ = _arr(lidar)
    cxy, ccls, _ = _arr(cam)
    if len(cam) and len(lidar):
        free = ~(_near(cxy, ccls, lxy, lcls) < RADIUS).any(1)
    else:
        free = np.ones(len(cam), bool)
    idx = np.nonzero(free)[0]
    keep = idx[_greedy(cxy[idx], ccls[idx], SAME_SENSOR)] if len(idx) else idx
    out = [dict(b, _modality="lidar") for b in lidar] + [dict(cam[i], _modality="camera") for i in keep]
    out.sort(key=lambda b: -b["detection_score"])
    return out[:MAX_BOXES]


def priority(kept, radar, ego_xy, detail=None):
    """kept: the tagged boxes of lidar_camera for the keyframe. radar: the radar detector's boxes.
    ego_xy: the vehicle's position, for the bearing of a camera box. Returns at most 500 boxes: the
    LiDAR-camera merge, then the radar boxes that are kept, strongest first."""
    kept = [dict(b) for b in kept]
    rad = sorted(radar, key=lambda b: -b["detection_score"])
    alone, taken = [], {}
    n_l = n_c = 0
    if rad:
        rxy, rcls, _ = _arr(rad)
        if kept:
            kxy, kcls, _ = _arr(kept)
            is_l = np.array([b["_modality"] == "lidar" for b in kept])
            d = _near(rxy, rcls, kxy, kcls)
            near_l = (d[:, is_l] < RADIUS).any(1) if is_l.any() else np.zeros(len(rad), bool)
            dc = np.where(is_l[None, :], np.inf, d)
            near_c = (dc.min(1) < RADIUS) & ~near_l if (~is_l).any() else np.zeros(len(rad), bool)
            which = dc.argmin(1)
            for i in np.nonzero(near_c)[0]:                   # strongest radar box first
                taken.setdefault(int(which[i]), int(i))
        else:
            near_l = near_c = np.zeros(len(rad), bool)
        n_l, n_c = int(near_l.sum()), int(near_c.sum())
        idx = np.nonzero(~near_l & ~near_c)[0]
        keep = idx[_greedy(rxy[idx], rcls[idx], SAME_SENSOR)] if len(idx) else idx
        alone = [dict(rad[i], _modality="radar") for i in keep]
        ego = np.asarray(ego_xy, dtype=float)
        for k_i, r_i in taken.items():
            k, r = kept[k_i], rad[r_i]
            v = np.asarray(k["translation"][:2], dtype=float) - ego
            norm = np.linalg.norm(v)
            if norm > 1e-6:
                new = ego + v / norm * np.linalg.norm(np.asarray(r["translation"][:2], dtype=float) - ego)
                k["translation"] = [float(new[0]), float(new[1]), float(k["translation"][2])]
            k["velocity"] = [float(r["velocity"][0]), float(r["velocity"][1])]
    out = kept + alone[:max(0, MAX_BOXES - len(kept))]
    if detail is not None:
        n_room = len(out) - len(kept)
        for key, v in (("radar_boxes", len(rad)), ("radar_dropped_near_lidar", n_l), ("radar_dropped_near_camera", n_c),
                       ("radar_dropped_near_radar", len(rad) - n_l - n_c - len(alone)), ("radar_dropped_for_the_500_limit", len(alone) - n_room),
                       ("radar_kept", n_room), ("camera_boxes_moved", len(taken)), ("boxes_out", len(out))):
            detail[key] = detail.get(key, 0) + v
    return [_clean(b) for b in out]


def wbf(sources, detail=None):
    """sources: {"lidar": [...], "camera": [...], "radar": [...]} with the detectors that take part
    (a detector whose sensor is missing is left out, and the number of detectors falls with it).
    Returns at most 500 boxes, strongest first."""
    n_det = len(sources)
    boxes = [dict(b, _modality=m) for m in ORDER if m in sources for b in sources[m]]
    boxes.sort(key=lambda b: -b["detection_score"])
    if not boxes:
        return []
    xy, cls, score = _arr(boxes)
    mod = np.array([ORDER.index(b["_modality"]) for b in boxes])
    out = []
    for c in np.unique(cls):
        idx = np.nonzero(cls == c)[0]
        m = len(idx)
        centre, wsum, has, members, n = np.zeros((m, 2)), np.zeros(m), np.zeros((m, 3), bool), [], 0
        for j in idx:
            k = -1
            if n:
                d = np.sqrt(((centre[:n] - xy[j]) ** 2).sum(1))
                d[has[:n, mod[j]]] = np.inf
                k = int(d.argmin())
                if not d[k] < WBF_RADIUS:
                    k = -1
            if k < 0:
                centre[n], wsum[n] = xy[j], score[j]
                has[n, mod[j]] = True
                members.append([j])
                n += 1
            else:
                centre[k] = (centre[k] * wsum[k] + score[j] * xy[j]) / (wsum[k] + score[j])
                wsum[k] += score[j]
                has[k, mod[j]] = True
                members[k].append(j)
        for k in range(n):
            mem = [boxes[j] for j in members[k]]
            if len(mem) == 1 and n_det == 1:
                out.append(mem[0])
                continue
            w = score[members[k]]
            seen = np.array([b["_modality"] != "radar" for b in mem])
            ws = w * seen if seen.any() else w             # height and vertical position: not from radar when another sensor saw it
            col = lambda f: np.array([f(b) for b in mem], dtype=float)
            box = dict(mem[0])                             # the strongest member: boxes were visited by score
            box["translation"] = [float(centre[k][0]), float(centre[k][1]), float((ws * col(lambda b: b["translation"][2])).sum() / ws.sum())]
            box["size"] = [float((w * col(lambda b: b["size"][0])).sum() / w.sum()), float((w * col(lambda b: b["size"][1])).sum() / w.sum()),
                           float((ws * col(lambda b: b["size"][2])).sum() / ws.sum())]
            box["velocity"] = [float((w * col(lambda b: b["velocity"][0])).sum() / w.sum()), float((w * col(lambda b: b["velocity"][1])).sum() / w.sum())]
            box["detection_score"] = float(w.mean() * len(mem) / n_det)
            box["_modality"] = "+".join(o for i, o in enumerate(ORDER) if has[k, i])
            out.append(box)
    out.sort(key=lambda b: -b["detection_score"])
    if detail is not None:
        for b in out:
            detail["clusters_" + b["_modality"]] = detail.get("clusters_" + b["_modality"], 0) + 1
        detail["boxes_out"] = detail.get("boxes_out", 0) + min(len(out), MAX_BOXES)
    return [_clean(b) for b in out[:MAX_BOXES]]


def merge_files(tokens, lidar=None, camera=None, radar=None, ego=None, rule="priority", kept=None):
    """Merge whole result dictionaries (token -> boxes). A sensor given as None is missing. kept: the
    tagged LiDAR-camera merge per token, if it has been computed already (priority rule). Returns the
    merged dictionary and the counts of what the rule did."""
    detail, out = {}, {}
    for t in tokens:
        L = (lidar or {}).get(t, [])
        C = (camera or {}).get(t, [])
        R = (radar or {}).get(t, [])
        if rule == "priority":
            k = kept[t] if kept is not None else lidar_camera(L, C)
            out[t] = priority(k, R, ego[t] if R else (0.0, 0.0), detail)
        else:
            src = {m: v for m, v, given in (("lidar", L, lidar), ("camera", C, camera), ("radar", R, radar)) if given is not None}
            out[t] = wbf(src, detail)
    return out, detail
