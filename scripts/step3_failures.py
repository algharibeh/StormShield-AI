"""Sensor failures for Step 3, applied at the input of a detector.

Each failure is one small change to a detector's public test pipeline (or, for one variant,
to the model), so that the same failure can be given to every system that is compared.
docs/STEP3_PLAN.md states the definitions and how they correspond to what the late-fusion
measurements applied.

  CONDITIONS          name -> what is changed
  apply_condition     edit an MMDetection3D config in place for one condition
  BlankImages         dead cameras: every pixel of every image is 0 before normalisation
  DropAllPoints       dead LiDAR: the point cloud holds no point
  KeepFraction        thinned LiDAR: exactly round(ratio * N) points kept, uniformly at random
  BEVFusionUnderFailure   BEVFusion with (a) a guard for an empty point cloud and
                          (b) the option to replace the camera BEV map by zeros

This module is imported inside the MMDetection3D environment (the repository root of
MMDetection3D must be importable, for projects.BEVFusion).
"""
import hashlib

import numpy as np

CONDITIONS = {
    "clean": dict(text="all sensors; the public test pipeline unchanged"),
    "cam_black": dict(blank_images=True,
                      text="cameras removed: every pixel of the six images set to 0 before normalisation"),
    "cam_featzero": dict(zero_camera_features=True,
                         text="cameras removed, branch-output variant: the camera bird's-eye-view map set to zero before the fusion layer"),
    "lidar_none": dict(drop_points=True,
                       text="LiDAR removed: the point cloud holds no point"),
    "sw1": dict(sweeps=1,
                text="LiDAR on a single sweep: sweeps_num 9 -> 1 in LoadPointsFromMultiSweeps (keyframe plus one earlier sweep)"),
    "thin_pilot": dict(point_sample=0.25,
                       text="LiDAR thinned as in the earlier degradation measurement: PointSample(num_points=0.25), which keeps a "
                            "random fraction between 25 % and 100 % of the points of each keyframe"),
    "thin25": dict(keep_fraction=0.25,
                   text="LiDAR thinned to 25 %: exactly a quarter of the aggregated points kept, uniformly at random"),
}
POINT_LOADERS = ("LoadPointsFromFile", "LoadPointsFromMultiSweeps")


def apply_condition(cfg, name, seed=0):
    """Edit cfg (an mmengine Config with a test_dataloader) for one condition. Returns the condition's entry."""
    cond = CONDITIONS[name]
    pipe = cfg.test_dataloader.dataset.pipeline
    if cond.get("sweeps") is not None:
        hit = [t for t in pipe if t["type"] == "LoadPointsFromMultiSweeps"]
        assert hit, "no multi-sweep loader in the test pipeline"
        for t in hit:
            t["sweeps_num"] = int(cond["sweeps"])
    last = max(i for i, t in enumerate(pipe) if t["type"] in POINT_LOADERS)
    if cond.get("point_sample") is not None:
        pipe.insert(last + 1, dict(type="PointSample", num_points=float(cond["point_sample"])))
    if cond.get("keep_fraction") is not None:
        pipe.insert(last + 1, dict(type="KeepFraction", ratio=float(cond["keep_fraction"]), seed=int(seed)))
    if cond.get("drop_points"):
        pipe.insert(last + 1, dict(type="DropAllPoints"))
    if cond.get("blank_images"):
        img = [i for i, t in enumerate(pipe) if t["type"] == "BEVLoadMultiViewImageFromFiles"]
        assert img, "this model reads no images"
        pipe.insert(img[0] + 1, dict(type="BlankImages"))
    if cond.get("zero_camera_features") or cond.get("drop_points"):
        assert cfg.model.type == "BEVFusion", "defined for BEVFusion only"
        cfg.model.type = "BEVFusionUnderFailure"
        cfg.model.zero_camera_features = bool(cond.get("zero_camera_features"))
    return cond


def frame_seed(results, seed):
    """A seed that depends on the keyframe, not on the order in which loader workers reach it."""
    key = results.get("lidar_path") or (results.get("lidar_points") or {}).get("lidar_path") or results.get("token") or ""
    key = str(key).replace(chr(92), "/").rsplit("/", 1)[-1]
    assert key, "the keyframe has no LiDAR file name to seed from"
    return [int(seed), int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)]


try:
    import torch
    from mmcv.transforms import BaseTransform
    from mmdet3d.registry import MODELS, TRANSFORMS
except ImportError:      # read outside the MMDetection3D environment: only the definitions above are used
    TRANSFORMS = None

if TRANSFORMS is not None:

    @TRANSFORMS.register_module()
    class BlankImages(BaseTransform):
        """Dead cameras. The images keep their shape and calibration; every pixel is 0."""

        def transform(self, results):
            results["img"] = [np.zeros_like(im) for im in results["img"]]
            return results

    @TRANSFORMS.register_module()
    class DropAllPoints(BaseTransform):
        """Dead LiDAR. The point cloud keeps its columns and holds no point."""

        def transform(self, results):
            results["points"] = results["points"][np.zeros(0, dtype=np.int64)]
            return results

    @TRANSFORMS.register_module()
    class KeepFraction(BaseTransform):
        """Keep exactly round(ratio * N) of the N points, uniformly at random without replacement.
        The draw is seeded from `seed` and the keyframe's LiDAR file name."""

        def __init__(self, ratio, seed=0):
            assert 0.0 < ratio <= 1.0
            self.ratio, self.seed = float(ratio), int(seed)

        def transform(self, results):
            pts = results["points"]
            n = len(pts)
            rng = np.random.default_rng(frame_seed(results, self.seed))
            idx = np.sort(rng.choice(n, int(round(self.ratio * n)), replace=False))
            results["points"] = pts[idx]
            return results

    try:
        from projects.BEVFusion.bevfusion import BEVFusion
    except Exception:    # the compiled operations are not built yet; the transforms above still register
        BEVFusion = None

    if BEVFusion is not None:

        @MODELS.register_module()
        class BEVFusionUnderFailure(BEVFusion):
            """BEVFusion with the same weights and forward pass, and two additions.

            An empty point cloud: the voxeliser and the sparse encoder are not called; the LiDAR
            bird's-eye-view map is all zeros, which is what the sparse encoder returns when no voxel
            is occupied. The camera branch still runs, and the depth map it takes from the LiDAR
            points is then all zeros.

            zero_camera_features: the camera bird's-eye-view map is replaced by zeros before the
            fusion layer (the camera branch delivers nothing)."""

            def __init__(self, *args, zero_camera_features=False, **kwargs):
                super().__init__(*args, **kwargs)
                self.zero_camera_features = bool(zero_camera_features)
                self._lidar_map = None

            def extract_img_feat(self, *args, **kwargs):
                x = super().extract_img_feat(*args, **kwargs)
                return torch.zeros_like(x) if self.zero_camera_features else x

            def extract_pts_feat(self, batch_inputs_dict):
                points = batch_inputs_dict["points"]
                empty = [len(p) == 0 for p in points]
                if not any(empty):
                    return super().extract_pts_feat(batch_inputs_dict)
                assert all(empty), "a batch must not mix empty and non-empty point clouds"
                if self._lidar_map is None:      # shape and type of the LiDAR map, from one occupied voxel
                    probe = points[0].new_zeros((1, points[0].shape[1]))
                    probe[0, :3] = points[0].new_tensor([1.0, 1.0, 0.0])
                    ref = super().extract_pts_feat({"points": [probe]})
                    self._lidar_map = (tuple(ref.shape[1:]), ref.dtype)
                shape, dtype = self._lidar_map
                return points[0].new_zeros((len(points),) + shape, dtype=dtype)
