"""Run CenterPoint on 5-dim .bin sweeps; save boxes/scores/labels per file.
Usage: echogap-detect <ckpt> <out_json> <bin...>
       echogap-detect --config <ft_config.py> <ckpt> <out_json> <bin...>   (a fine-tuned detector)"""
import json
import sys

import numpy as np
from mmdet3d.apis import LidarDet3DInferencer



def main():
    args = sys.argv[1:]
    model = "centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d"
    if args[0] == "--config":
        import echogap.ft_mmdet  # noqa: F401  registers the fine-tuning dataset class named in the config
        model, args = args[1], args[2:]
    ckpt, out_json, bins = args[0], args[1], args[2:]
    inf = LidarDet3DInferencer(model=model, weights=ckpt, device="cuda:0")
    res_all = {}
    for b in bins:
        r = inf(dict(points=b), return_datasamples=True, show=False)["predictions"][0].pred_instances_3d
        res_all[b] = dict(
            boxes=r.bboxes_3d.tensor.cpu().numpy().tolist(),
            scores=r.scores_3d.cpu().numpy().tolist(),
            labels=r.labels_3d.cpu().numpy().tolist(),
        )
        s = np.array(res_all[b]["scores"])
        print(f"{b.split('/')[-1]}: {int((s >= 0.3).sum())} dets @0.3, {int((s >= 0.5).sum())} @0.5")
    json.dump(res_all, open(out_json, "w"))
    print("DETECT_BINS_OK")


if __name__ == "__main__":
    main()
