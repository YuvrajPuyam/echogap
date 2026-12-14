"""mmdet3d dataset class for the fine-tuning study. Imported by scripts/ft_train.py (custom_imports) and by
echogap-detect --config. Needs mmdet3d, so it is only imported inside the container."""
import numpy as np
from mmdet3d.datasets import Det3DDataset
from mmdet3d.registry import DATASETS
from mmdet3d.structures import LiDARInstance3DBoxes

from echogap.ftdata import CLASSES


if "EchoGapFTDataset" not in DATASETS.module_dict:
    @DATASETS.register_module()
    class EchoGapFTDataset(Det3DDataset):
        """Infos written by `echogap-ft infos`: bbox_3d = x, y, z_bottom, dx, dy, dz, yaw (LiDAR frame)."""
        METAINFO = dict(classes=CLASSES)

        def parse_ann_info(self, info):
            ann = super().parse_ann_info(info)
            if ann is None or len(ann.get("gt_bboxes_3d", [])) == 0:
                ann = dict(gt_bboxes_3d=np.zeros((0, 7), np.float32), gt_labels_3d=np.zeros(0, np.int64))
            b = np.asarray(ann["gt_bboxes_3d"], np.float32).reshape(-1, 7)
            b = np.c_[b, np.zeros((len(b), 2), np.float32)]          # zero velocity: the head's code_size is 9
            ann["gt_bboxes_3d"] = LiDARInstance3DBoxes(b, box_dim=9, origin=(0.5, 0.5, 0.0))  # bottom centre
            return ann
