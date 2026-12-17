"""Build detector inputs on CPU, so a GPU job only has to run the detector.

  echogap-prep real       <pandaset_root> <out_dir> [--scenes ...]          real sweeps (exact EchoGap real)
  echogap-prep floor      <real_dir> <out_dir> [--noise-m 0.012 --drop 0.065] noise-floor sweeps from real ones
  echogap-prep neighbour  <pandaset_root> <out_dir> [--scenes ...]          nearest training frame, moved into the eval frame
  echogap-prep swap       <real_dir> <render_dir> <out_dir>                 channel-swap hybrids (true pose only)

Legacy noise control only. The defaults are historical settings, not a measured range error.
For calibrated trials use scripts/prepare_fidelity.py. Each real point
moves along its ray by N(0, noise_m); 'floorB' also drops a random `drop` share of points. Seeded.
Channel swap: every rendered point is paired with its nearest real point (same scan, true pose):
  swapA = real geometry + intensity of the nearest rendered point
  swapB = rendered geometry + intensity of the nearest real point
If swapA keeps most of the real-vs-render agreement loss, intensity carries it; if swapB does, geometry does."""
import argparse
from pathlib import Path

import numpy as np

from echogap.gt import eval_frames, lidar_to_world, not_ego
from echogap.submission import SCENES

VALID_MAX_M = 500.0


def _read_frame(seq_dir, frame):
    import pandas as pd
    df = pd.read_pickle(Path(seq_dir) / f"lidar/{frame:02d}.pkl.gz")
    df = df[df["d"] == 0]
    return df[["x", "y", "z"]].to_numpy(), df["i"].to_numpy()


def sweep_in_frame(seq_dir, src_frame, dst_frame):
    """Pandar64 points of src_frame expressed in the lidar frame of dst_frame, ego points removed."""
    pw, inten = _read_frame(seq_dir, src_frame)
    w2l = np.linalg.inv(lidar_to_world(seq_dir, dst_frame))
    pl = (w2l @ np.c_[pw, np.ones(len(pw))].T).T[:, :3]
    keep = not_ego(pl)
    return np.c_[pl[keep], inten[keep], np.zeros(keep.sum())].astype(np.float32)


def load(p):
    a = np.fromfile(p, np.float32).reshape(-1, 5)
    return a[np.linalg.norm(a[:, :3], axis=1) < VALID_MAX_M]


def floor(real, noise_m, drop, rng):
    out = real.copy()
    r = np.linalg.norm(out[:, :3], axis=1, keepdims=True)
    out[:, :3] *= 1 + rng.normal(0, noise_m, (len(out), 1)) / np.maximum(r, 1e-6)
    a = out
    b = out[rng.random(len(out)) >= drop]
    return a, b


def nearest_train_frame(frame, n_frames=80):
    train = np.setdiff1d(np.arange(n_frames), eval_frames(n_frames))
    return int(train[np.argmin(np.abs(train - frame))])


def swap(real, rend):
    from scipy.spatial import cKDTree
    _, j_r = cKDTree(rend[:, :3]).query(real[:, :3])   # for each real point, nearest rendered point
    _, j_o = cKDTree(real[:, :3]).query(rend[:, :3])   # for each rendered point, nearest real point
    a = real.copy()
    a[:, 3] = rend[j_r, 3]
    b = rend.copy()
    b[:, 3] = real[j_o, 3]
    return a, b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("real"); p.add_argument("pandaset_root"); p.add_argument("out"); p.add_argument("--scenes", nargs="+", default=list(SCENES)); p.add_argument("--scans", type=int, default=10)
    p = sub.add_parser("floor"); p.add_argument("real_dir"); p.add_argument("out"); p.add_argument("--noise-m", type=float, default=0.012); p.add_argument("--drop", type=float, default=0.065); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("neighbour"); p.add_argument("pandaset_root"); p.add_argument("out"); p.add_argument("--scenes", nargs="+", default=list(SCENES)); p.add_argument("--scans", type=int, default=10)
    p = sub.add_parser("swap"); p.add_argument("real_dir"); p.add_argument("render_dir"); p.add_argument("out")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = eval_frames()
    n = 0
    if a.cmd in ("real", "neighbour"):
        for s in a.scenes:
            for k in range(a.scans):
                f = int(frames[k])
                if a.cmd == "real":
                    sweep_in_frame(Path(a.pandaset_root) / s, f, f).tofile(out / f"{s}_s{k:02d}_real.bin")
                else:
                    sweep_in_frame(Path(a.pandaset_root) / s, nearest_train_frame(f), f).tofile(out / f"{s}_s{k:02d}_neighbour.bin")
                n += 1
    elif a.cmd == "floor":
        rng = np.random.default_rng(a.seed)
        for p_ in sorted(Path(a.real_dir).glob("*_real.bin")):
            fa, fb = floor(load(p_), a.noise_m, a.drop, rng)
            stem = p_.name[: -len("_real.bin")]
            fa.tofile(out / f"{stem}_floorA.bin")
            fb.tofile(out / f"{stem}_floorB.bin")
            n += 2
    elif a.cmd == "swap":
        for p_ in sorted(Path(a.real_dir).glob("*_real.bin")):
            stem = p_.name[: -len("_real.bin")]
            r = Path(a.render_dir) / f"{stem}_dx0_dy0_dz0.bin"
            if not r.exists():
                continue
            sa, sb = swap(load(p_), load(r))
            sa.tofile(out / f"{stem}_swapA.bin")
            sb.tofile(out / f"{stem}_swapB.bin")
            n += 2
    print(f"{a.cmd}: wrote {n} sweeps -> {out}")


if __name__ == "__main__":
    main()
