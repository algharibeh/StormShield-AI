"""Info file for the validation keyframes of one nuScenes blob, in the format MMDetection3D v1.4.0 reads.

A trainval blob holds 85 consecutive scenes. Only the validation scenes of the named blob whose
LiDAR keyframes are on disk are converted, so keyframes of another blob left on the disk are not
listed and the training scenes are not read. Writes <dataroot>/nuscenes_infos_val.pkl.

Run from the root of the MMDetection3D repository:
  python step3_blob_infos.py DATAROOT v1.0-trainval BLOB
"""
import json
import os
import sys


def main():
    root, version, blob = sys.argv[1], sys.argv[2], int(sys.argv[3])
    sys.path.insert(0, os.getcwd())
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(os.path.join("data", "nuscenes")):
        os.symlink(root, os.path.join("data", "nuscenes"))      # update_infos_to_v2 reads ./data/nuscenes
    import mmengine
    from nuscenes.utils.splits import create_splits_scenes
    from tools.dataset_converters import nuscenes_converter as nc
    from tools.dataset_converters.update_infos_to_v2 import update_pkl_infos

    val = set(create_splits_scenes()["val"])
    avail_tokens = set()

    def get_available_scenes(nusc):
        names = sorted(s["name"] for s in nusc.scene)
        in_blob = {n for i, n in enumerate(names) if i // 85 + 1 == blob}
        avail = []
        for scene in nusc.scene:
            if scene["name"] not in in_blob or scene["name"] not in val:
                continue
            sample = nusc.get("sample", scene["first_sample_token"])
            sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            if os.path.exists(os.path.join(nusc.dataroot, sd["filename"])):
                avail.append(scene)
                avail_tokens.add(scene["token"])
        return avail

    nc.get_available_scenes = get_available_scenes
    track = mmengine.track_iter_progress

    def track_filtered(items, *a, **k):
        items = [s for s in items if not (isinstance(s, dict) and "scene_token" in s) or s["scene_token"] in avail_tokens]
        return track(items, *a, **k)

    mmengine.track_iter_progress = track_filtered
    for split in ("train", "val"):
        old = os.path.join(root, f"nuscenes_infos_{split}.pkl")
        if os.path.exists(old):
            os.remove(old)
    nc.create_nuscenes_infos(root, "nuscenes", version=version, max_sweeps=10)
    pkl = os.path.join(root, "nuscenes_infos_val.pkl")
    frames = len(mmengine.load(pkl)["infos"])
    if frames == 0:
        raise SystemExit(f"blob {blob:02d}: no validation keyframe on disk")
    update_pkl_infos("nuscenes", out_dir=root, pkl_path=pkl)
    frames_v2 = len(mmengine.load(pkl)["data_list"])
    print("STEP3_INFOS " + json.dumps(dict(blob=blob, scenes=len(avail_tokens), keyframes=frames_v2)), flush=True)


if __name__ == "__main__":
    main()
