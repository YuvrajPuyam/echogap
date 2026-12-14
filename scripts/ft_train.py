"""Fine-tune the nuScenes CenterPoint (pillar, circle NMS) on one EchoGap fine-tuning set.
Runs inside the mmdet3d container. Usage:
  python scripts/ft_train.py <train_info.pkl> <work_dir> <init_ckpt> [--iters 4000] [--batch 8] [--lr 5e-5] [--seed 0]

Same recipe for A, B1 and B2: same initial weights, same augmentation, same number of ITERATIONS
(not epochs), so B2's five times larger set does not also buy five times more gradient steps.
Changes from the nuScenes config: single-sweep 5-dim input (x, y, z, intensity, 0) as at test time;
no GT-database paste (ObjectSample); velocity targets are zero and get loss weight 0 (one sweep has no
velocity); iteration-based schedule with warm-up + cosine. Writes <work_dir>/ft_config.py and
<work_dir>/final.pth, which `echogap-detect --config` uses."""
import argparse
from pathlib import Path

BASE = "centerpoint/centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py"
CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle",
           "pedestrian", "traffic_cone"]
PCR = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]


def base_config():
    from mmengine.config import Config
    try:
        return Config.fromfile("mmdet3d::" + BASE)
    except Exception:  # older mmengine: read the config shipped inside the installed package
        import mmdet3d
        root = Path(mmdet3d.__file__).parent
        for cand in (root / ".mim" / "configs" / BASE, root.parent / "configs" / BASE):
            if cand.exists():
                return Config.fromfile(str(cand))
        raise


def make_config(info, work_dir, init_ckpt, iters, batch, lr, seed):
    cfg = base_config()
    cfg.custom_imports = dict(imports=["echogap.ft_mmdet"], allow_failed_imports=False)
    load = dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=5, use_dim=5)
    train_pipeline = [
        load,
        dict(type="LoadAnnotations3D", with_bbox_3d=True, with_label_3d=True),
        dict(type="GlobalRotScaleTrans", rot_range=[-0.3925, 0.3925], scale_ratio_range=[0.95, 1.05],
             translation_std=[0, 0, 0]),
        dict(type="RandomFlip3D", sync_2d=False, flip_ratio_bev_horizontal=0.5, flip_ratio_bev_vertical=0.5),
        dict(type="PointsRangeFilter", point_cloud_range=PCR),
        dict(type="ObjectRangeFilter", point_cloud_range=PCR),
        dict(type="ObjectNameFilter", classes=CLASSES),
        dict(type="PointShuffle"),
        dict(type="Pack3DDetInputs", keys=["points", "gt_bboxes_3d", "gt_labels_3d"]),
    ]
    test_pipeline = [load, dict(type="Pack3DDetInputs", keys=["points"])]
    ds = dict(type="EchoGapFTDataset", data_root="", ann_file=str(info), data_prefix=dict(pts=""),
              pipeline=train_pipeline, metainfo=dict(classes=CLASSES), modality=dict(use_lidar=True, use_camera=False),
              test_mode=False, box_type_3d="LiDAR")
    cfg.train_dataloader = dict(batch_size=batch, num_workers=8, persistent_workers=True,
                                sampler=dict(type="InfiniteSampler", shuffle=True), dataset=ds)
    for k in ("val_dataloader", "val_evaluator", "val_cfg", "test_dataloader", "test_evaluator", "test_cfg"):
        cfg[k] = None   # training only; mmengine wants each loop's three keys all set or all None
    cfg.train_cfg = dict(type="IterBasedTrainLoop", max_iters=iters, val_interval=iters + 1)
    cfg.model.train_cfg.pts.code_weights = [1.0] * 8 + [0.0, 0.0]
    cfg.optim_wrapper = dict(type="OptimWrapper", optimizer=dict(type="AdamW", lr=lr, weight_decay=0.01),
                             clip_grad=dict(max_norm=35, norm_type=2))
    warm = min(200, iters // 10)
    cfg.param_scheduler = [
        dict(type="LinearLR", start_factor=0.1, by_epoch=False, begin=0, end=warm),
        dict(type="CosineAnnealingLR", T_max=iters - warm, eta_min=lr * 0.01, by_epoch=False, begin=warm, end=iters),
    ]
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=iters, by_epoch=False, max_keep_ckpts=1)
    cfg.default_hooks.logger = dict(type="LoggerHook", interval=50)
    cfg.log_processor = dict(by_epoch=False)
    cfg.load_from, cfg.resume = str(init_ckpt), False
    cfg.randomness = dict(seed=seed, deterministic=False)
    cfg.work_dir = str(work_dir)
    cfg.pop("db_sampler", None)
    # the inference config (read by LidarDet3DInferencer) additionally needs the single-sweep test pipeline
    infer = cfg.copy()
    infer.test_dataloader = dict(batch_size=1, num_workers=1, sampler=dict(type="DefaultSampler", shuffle=False),
                                 dataset=dict(ds, pipeline=test_pipeline, test_mode=True))
    return cfg, infer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("info"), ap.add_argument("work_dir"), ap.add_argument("init_ckpt")
    ap.add_argument("--iters", type=int, default=4000), ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5), ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="write the config and stop")
    a = ap.parse_args()
    wd = Path(a.work_dir); wd.mkdir(parents=True, exist_ok=True)
    cfg, infer = make_config(a.info, wd, a.init_ckpt, a.iters, a.batch, a.lr, a.seed)
    infer.dump(str(wd / "ft_config.py"))
    print("wrote", wd / "ft_config.py")
    if a.dry_run:
        return
    from mmengine.runner import Runner
    runner = Runner.from_cfg(cfg)
    runner.train()
    last = sorted(wd.glob("iter_*.pth"), key=lambda p: int(p.stem.split("_")[1]))[-1]
    (wd / "final.pth").unlink(missing_ok=True)
    (wd / "final.pth").symlink_to(last.name)
    print("FT_TRAIN_OK", last)


if __name__ == "__main__":
    main()
