"""Reconstruction figures for the README: real vs re-simulated, same viewpoint, no metrics.

  lidar: python scripts/make_recon_figures.py lidar <out.png|.gif> --real DIR --splatad DIR [--neurad DIR] --scene 028 --scans 0 [1 ...]
  rgb:   python scripts/make_recon_figures.py rgb <out.png|.gif> --real-cam DIR --splatad-mp4 FILE [--neurad-mp4 FILE] --frames 1 [3 ...]

Lidar panels are drawn with one virtual chase camera behind and above the sensor (PandaSet lidar
frame: z up, ego drives along -y), points coloured by intensity on one shared scale. Sweep files are
EchoGap .bin (x, y, z, intensity, t); points beyond 500 m (missing-return placeholders) are dropped.
RGB panels pair the real front-camera JPG of PandaSet frame k with frame k of a render_rgb.py video
(left half = driven path; the video holds all 80 frames in time order)."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (11, 14, 20)
FG = (225, 230, 238)
SUB = (140, 148, 163)
PANEL_W, PANEL_H = 760, 430
RGB_W, RGB_H = 640, 360
CROP_TOP = 44  # px, applied to every RGB panel (hides the label render_rgb.py burns into the corner)
TURBO = np.array([[.19, .07, .23], [.16, .55, .95], [.3, .95, .5], [.98, .73, .2], [.8, .1, .05]])


def font(size, bold=False):
    import matplotlib
    f = Path(matplotlib.get_data_path()) / "fonts/ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(f), size)


def colormap(t):
    t = np.clip(t, 0, 1) * (len(TURBO) - 1)
    i = np.minimum(t.astype(int), len(TURBO) - 2)
    u = (t - i)[:, None]
    return TURBO[i] * (1 - u) + TURBO[i + 1] * u


def load_bin(p):
    a = np.fromfile(p, np.float32).reshape(-1, 5)
    return a[np.linalg.norm(a[:, :3], axis=1) < 500]


def look_at(eye, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, f])  # rows: camera x (right), y (up), z (forward)


EYE, TARGET, FOV_DEG = (0.0, 16.0, 9.0), (0.0, -22.0, -2.0), 62
BOX_COL = (255, 255, 255)


def project(xyz, w=PANEL_W, h=PANEL_H):
    """Chase-camera projection: pixel u, v and depth z for points [N, 3] in the lidar frame."""
    eye = np.asarray(EYE, float)
    pc = (np.asarray(xyz, float) - eye) @ look_at(eye, TARGET).T
    fpx = 0.5 * w / np.tan(np.radians(FOV_DEG) / 2)
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return w / 2 + fpx * pc[:, 0] / z, h / 2 - fpx * pc[:, 1] / z, z


def det_boxes(entry, thr=0.5):
    """mmdet3d LiDAR boxes (x, y, z_bottom, dx, dy, dz, yaw, ...) at score >= thr."""
    return [b[:7] for b, sc in zip(entry["boxes"], entry["scores"]) if sc >= thr]


def draw_boxes(img, boxes):
    """Draw 3D box edges on a rendered panel (same camera as render_points)."""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for x, y, zb, dx, dy, dz, yaw in boxes:
        c, s_ = np.cos(yaw), np.sin(yaw)
        base = [(dx / 2, dy / 2), (-dx / 2, dy / 2), (-dx / 2, -dy / 2), (dx / 2, -dy / 2)]
        pts = [(x + c * a - s_ * b, y + s_ * a + c * b, zb + hz) for hz in (0, dz) for a, b in base]
        u, v, z = project(pts)
        for i, j in E:
            if z[i] > 0.5 and z[j] > 0.5:
                d.line([(u[i], v[i]), (u[j], v[j])], fill=BOX_COL, width=2)
    return np.asarray(im)


def render_points(pts, w=PANEL_W, h=PANEL_H):
    """Perspective splat with painter's order (far first). Colour = intensity, shared scale 0-60 (gamma 0.6)."""
    u, v, z = project(pts[:, :3], w, h)
    m = z > 0.5
    u, v, z, inten = u[m], v[m], z[m], pts[m, 3]
    u, v = u.astype(int), v.astype(int)
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z, inten = u[inb], v[inb], z[inb], inten[inb]
    col = (colormap((inten / 60.0) ** 0.6) * 255).astype(np.uint8)
    order = np.argsort(-z)
    u, v, z, col = u[order], v[order], z[order], col[order]
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = BG
    size = np.clip(40.0 / z, 1, 3).astype(int)  # near points get a bigger footprint
    for s in (1, 2, 3):
        sel = size >= s
        for du in range(s):
            for dv in range(s):
                uu, vv = np.clip(u[sel] + du, 0, w - 1), np.clip(v[sel] + dv, 0, h - 1)
                img[vv, uu] = col[sel]
    return img


def compose(panels, labels, title, subtitle):
    n = len(panels)
    ph, pw = panels[0].shape[:2]
    gap, top, side = 14, 86, 14
    W, H = side * 2 + n * pw + (n - 1) * gap, top + ph + 34
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((W // 2, 16), title, fill=FG, font=font(24, True), anchor="mt")
    d.text((W // 2, 50), subtitle, fill=SUB, font=font(15), anchor="mt")
    for k, (p, lab) in enumerate(zip(panels, labels)):
        x = side + k * (pw + gap)
        canvas.paste(Image.fromarray(p), (x, top))
        d.text((x + pw // 2, top + ph + 8), lab, fill=FG, font=font(16, True), anchor="mt")
    return canvas


def save(frames, out, fps=2):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gif":
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    else:
        frames[0].save(out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(frames)} frame(s))")


def lidar(a):
    dets = {}
    for f in a.detections or []:
        dets.update({Path(k).name: v for k, v in json.load(open(f)).items()})
    frames = []
    for s in a.scans:
        stem = f"{a.scene}_s{s:02d}"
        files = [("Real Pandar64 Sweep", Path(a.real) / f"{stem}_real.bin")]
        for name, d in (("SplatAD (3D Gaussians, Rasterized)", a.splatad), ("NeuRAD (Neural Field, Ray-Traced)", a.neurad)):
            if d:
                files.append((name, Path(d) / f"{stem}_dx0_dy0_dz0.bin"))
        panels, labels = [], []
        for name, f in files:
            img = render_points(load_bin(f))
            if dets:
                img = draw_boxes(img, det_boxes(dets[f.name]))
            panels.append(img)
            labels.append(name)
        sub = f"PandaSet Scene {a.scene}  ·  Held-Out Scan {s}  ·  Colour = Return Intensity"
        if dets:
            sub += "  ·  White Boxes = CenterPoint Detections, Score ≥ 0.5"
        frames.append(compose(panels, labels, "Lidar: Real Vs Re-Simulated At The Recorded Pose", sub))
    save(frames, a.out)


def rgb(a):
    import imageio.v3 as iio
    vids = [("SplatAD", iio.imread(a.splatad_mp4, index=None))]
    if a.neurad_mp4:
        vids.append(("NeuRAD", iio.imread(a.neurad_mp4, index=None)))
    frames = []
    for k in a.frames:
        real = Image.open(Path(a.real_cam) / f"{k:02d}.jpg").convert("RGB")
        panels, labels = [], ["Real Front Camera"]
        for name, v in vids:
            f = v[k]
            if f.shape[1] > 2.5 * f.shape[0]:  # side-by-side clip (driven path | moved): keep the left half
                f = f[:, : f.shape[1] // 2]
            panels.append(np.asarray(Image.fromarray(f).resize((RGB_W, RGB_H), Image.LANCZOS)))
            labels.append(f"{name} Render")
        panels.insert(0, np.asarray(real.resize((RGB_W, RGB_H), Image.LANCZOS)))
        panels = [p_[CROP_TOP:] for p_ in panels]  # render_rgb.py burns a label into the top-left corner
        frames.append(compose(panels, labels, "Camera: Real Vs Re-Simulated At The Recorded Pose",
                              f"PandaSet Scene {a.scene}  ·  Held-Out Frame {k}"))
    save(frames, a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lidar")
    p.add_argument("out"); p.add_argument("--real", required=True); p.add_argument("--splatad"); p.add_argument("--neurad")
    p.add_argument("--detections", nargs="+", help="echogap-detect JSON file(s); draws boxes at score >= 0.5")
    p.add_argument("--scene", default="028"); p.add_argument("--scans", type=int, nargs="+", default=[0])
    p = sub.add_parser("rgb")
    p.add_argument("out"); p.add_argument("--real-cam", required=True); p.add_argument("--splatad-mp4", required=True)
    p.add_argument("--neurad-mp4"); p.add_argument("--scene", default="028"); p.add_argument("--frames", type=int, nargs="+", default=[1])
    a = ap.parse_args()
    lidar(a) if a.cmd == "lidar" else rgb(a)


if __name__ == "__main__":
    main()
