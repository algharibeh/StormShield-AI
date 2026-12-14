"""Step 4: the two data transforms of the radar-only detector (docs/STEP4_PLAN.md).

RadarAugment   random flips, rotation and scaling of one keyframe. MMDetection3D's own transforms
               move the positions of the points and leave their other columns alone, which would
               leave the radar velocity of a return pointing in its old direction. Here the same
               transformation is applied to the positions and velocity components of the returns
               and to the boxes with their velocities.
RadarKeepOne   a keyframe left with no return gets one zero point, so that the network has an input.

augment_arrays is the plain arithmetic, on arrays, and is tested on its own (step4_detector.py unit).

Columns of a return: x, y, z, radar cross-section, vx, vy, age, flag.
Columns of a box:    x, y, z, dx, dy, dz, yaw, vx, vy.
"""
import numpy as np


def augment_arrays(points, boxes, angle, scale, flip_x, flip_y):
    """Rotate by angle about the vertical axis, scale, then mirror (flip_x: y -> -y, flip_y: x -> -x).
    points [n, >=6] and boxes [m, 9] are changed in the same way; copies are returned."""
    p, b = np.array(points, dtype=np.float64), np.array(boxes, dtype=np.float64)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    p[:, 0:2] = p[:, 0:2] @ rot.T
    p[:, 4:6] = p[:, 4:6] @ rot.T
    b[:, 0:2] = b[:, 0:2] @ rot.T
    b[:, 7:9] = b[:, 7:9] @ rot.T
    b[:, 6] += angle
    p[:, 0:3] *= scale
    p[:, 4:6] *= scale
    b[:, 0:6] *= scale
    b[:, 7:9] *= scale
    if flip_x:
        p[:, 1] *= -1
        p[:, 5] *= -1
        b[:, 1] *= -1
        b[:, 8] *= -1
        b[:, 6] = -b[:, 6]
    if flip_y:
        p[:, 0] *= -1
        p[:, 4] *= -1
        b[:, 0] *= -1
        b[:, 7] *= -1
        b[:, 6] = np.pi - b[:, 6]
    b[:, 6] = (b[:, 6] + np.pi) % (2 * np.pi) - np.pi
    return p, b


try:
    import torch
    from mmcv.transforms import BaseTransform
    from mmdet3d.registry import TRANSFORMS
except ImportError:                                  # the arithmetic can be tested without MMDetection3D
    TRANSFORMS = None

if TRANSFORMS is not None:

    @TRANSFORMS.register_module()
    class RadarAugment(BaseTransform):

        def __init__(self, rot_range=(-0.3925, 0.3925), scale_range=(0.95, 1.05), flip_x=0.5, flip_y=0.5):
            self.rot_range, self.scale_range, self.flip_x, self.flip_y = rot_range, scale_range, flip_x, flip_y

        def transform(self, results):
            angle = np.random.uniform(*self.rot_range)
            scale = np.random.uniform(*self.scale_range)
            fx, fy = np.random.rand() < self.flip_x, np.random.rand() < self.flip_y
            pts, box = results["points"], results["gt_bboxes_3d"]
            p, b = augment_arrays(pts.tensor.numpy(), box.tensor.numpy(), angle, scale, fx, fy)
            pts.tensor = torch.from_numpy(p).to(pts.tensor.dtype)
            box.tensor = torch.from_numpy(b).to(box.tensor.dtype)        # bottom centre in, bottom centre out
            results["radar_aug"] = dict(angle=float(angle), scale=float(scale), flip_x=bool(fx), flip_y=bool(fy))
            return results

    @TRANSFORMS.register_module()
    class RadarKeepOne(BaseTransform):

        def transform(self, results):
            pts = results["points"]
            if pts.tensor.shape[0] == 0:
                pts.tensor = torch.zeros((1, pts.tensor.shape[1]), dtype=pts.tensor.dtype)
            return results

    from mmengine.hooks import Hook
    from mmdet3d.models.dense_heads.centerpoint_head import CenterHead
    from mmdet3d.registry import HOOKS, MODELS

    @MODELS.register_module()
    class RadarCenterHead(CenterHead):
        """CenterHead whose loss is computed in single precision, also when the network runs in half precision
        (in half precision a confident score rounds to 1 and the logarithm in the heatmap loss is no longer finite)."""

        def get_targets(self, batch_gt_instances_3d):
            """The same targets, computed on the processor: the many small operations per box cost several times
            more on the graphics card than the arithmetic itself."""
            dev = batch_gt_instances_3d[0].labels_3d.device
            out = super().get_targets([g.to("cpu") for g in batch_gt_instances_3d])
            return tuple([t.to(dev) for t in group] for group in out)

        def loss_by_feat(self, preds_dicts, batch_gt_instances_3d, *args, **kwargs):
            preds_dicts = tuple([{k: v.float() for k, v in d.items()} for d in level] for level in preds_dicts)
            with torch.autocast("cuda", enabled=False):
                return super().loss_by_feat(preds_dicts, batch_gt_instances_3d, *args, **kwargs)

    @HOOKS.register_module()
    class RadarTrainHook(Hook):
        """Sets the heatmap bias the head is designed to start from, and stops a run whose loss is no longer finite.

        MMDetection3D keeps the class-group heads in a plain module list, so its weight initialisation never reaches them
        and the bias of the heatmap layers stays near zero instead of the head's init_bias (-2.19)."""

        def before_train(self, runner):
            if runner.iter == 0:
                model = runner.model.module if hasattr(runner.model, "module") else runner.model
                for t in model.pts_bbox_head.task_heads:
                    t.heatmap[-1].bias.data.fill_(t.init_bias)
                runner.logger.info("heatmap bias of %d class groups set to %s" % (len(model.pts_bbox_head.task_heads), model.pts_bbox_head.task_heads[0].init_bias))

        def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            scaler = getattr(runner.optim_wrapper, "loss_scaler", None)
            if scaler is not None:                                   # the half-precision loss scale, logged with the loss
                runner.message_hub.update_scalar("train/amp_scale", float(scaler.get_scale()))
            loss = (outputs or {}).get("loss")
            if loss is not None and not bool(torch.isfinite(loss).all()):
                raise RuntimeError(f"the loss is not finite at iteration {runner.iter}")
