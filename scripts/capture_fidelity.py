"""Record matched ray inputs and detector sweeps for one SplatAD scene."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from nerfstudio.data.utils.dataloaders import FixedIndicesEvalDataloader
from nerfstudio.utils.eval_utils import eval_setup


def write_sweep(path, xyz, intensity):
    data = np.column_stack((xyz, intensity, np.zeros(len(xyz)))).astype('<f4')
    if not np.isfinite(data).all() or np.any((intensity < 0) | (intensity > 255)):
        raise ValueError(f"Invalid sweep: {path}")
    data.tofile(path)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("scene")
    parser.add_argument("out", type=Path)
    parser.add_argument("--scans", type=int, default=10)
    parser.add_argument("--side", type=Path, help="Also render both 3 m lateral offsets")
    args = parser.parse_args()
    _, pipeline, checkpoint, step = eval_setup(args.config, test_mode="test")
    model = pipeline.model.eval()
    dataset = pipeline.datamanager.eval_lidar_dataset
    if step != 30000 or len(dataset) != 40 or not 0 < args.scans <= len(dataset):
        raise ValueError((step, len(dataset), args.scans))
    loader = FixedIndicesEvalDataloader(dataset=dataset, device=pipeline.device, num_workers=0)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for scan in range(args.scans):
        stem = f"{args.scene}_s{scan:02d}"
        lidar, batch = loader.get_camera(scan)
        real = batch["lidar"].detach().cpu().numpy()
        real = real[np.linalg.norm(real[:, :3], axis=1) < 500]
        write_sweep(args.out / f"{stem}_real.bin", real[:, :3], real[:, 3] * 255)
        outputs, batch = model.get_outputs_for_lidar(lidar, batch=batch)
        valid = outputs["points_valid"].flatten().bool()
        gt_return = batch["raster_pts_did_return"].flatten().bool()
        prob = outputs["ray_drop_prob"].flatten()
        keep = valid & (prob < 0.5)
        depth = batch["raster_pts"][..., 2].flatten()
        assert torch.equal(valid, depth > 0)
        hit = valid & gt_return
        if not hit.any() or not torch.isfinite(prob[valid]).all():
            raise ValueError(stem)
        xyz = outputs["points"].reshape(-1, 3)[keep].cpu().numpy()
        intensity = outputs["intensity"].flatten()[keep].cpu().numpy()
        write_sweep(args.out / f"{stem}_dx0_dy0_dz0.bin", xyz, intensity * 255)
        # Each array has one entry per valid ray, in the same order. Do not
        # try to align two point clouds after their drop masks have been applied.
        def array(x):
            return x.flatten()[valid].cpu().numpy()
        np.savez(args.out / f"{stem}.npz", returned=array(gt_return), drop_prob=array(prob),
                 gt_m=array(depth), pred_m=array(outputs["median_depth"]),
                 gt_intensity=array(batch["raster_pts"][..., 4]), pred_intensity=array(outputs["intensity"]))
        pred, gt = model.filter_lidar_pred_and_gt(outputs, batch)
        row = dict(scene=args.scene, scan=scan, real=len(real), render=len(xyz),
                   valid_rays=int(valid.sum()), gt_returns=int(hit.sum()),
                   model_median_squared_m2=float(model.median_l2(pred["median_depth"], gt["depth"])),
                   model_mean_squared_relative=float(model.mean_rel_l2(pred["median_depth"], gt["depth"])))
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    manifest = dict(config=str(args.config), checkpoint=str(checkpoint), step=int(step),
                    torch=torch.__version__, device=torch.cuda.get_device_name(), rows=rows)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    if args.side:
        args.side.mkdir(parents=True, exist_ok=True)
        for scan in range(args.scans):
            stem = f"{args.scene}_s{scan:02d}"
            lidar0, batch0 = loader.get_camera(scan)
            for dx in (3, -3):
                lidar = copy.deepcopy(lidar0)
                pose = lidar.lidar_to_worlds[0]
                pose[:3, 3] += dx * pose[:3, 0]
                out, _ = model.get_outputs_for_lidar(lidar, batch=copy.deepcopy(batch0))
                kept = out["points_valid"].flatten() & (out["ray_drop_prob"].flatten() < 0.5)
                points = out["points"].reshape(-1, 3)[kept].cpu().numpy()
                points[:, 0] += dx
                intensity = out["intensity"].flatten()[kept].cpu().numpy()
                write_sweep(args.side / f"{stem}_dx{dx}_dy0_dz0.bin", points, intensity * 255)


if __name__ == "__main__":
    main()
