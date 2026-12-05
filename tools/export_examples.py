"""Export test-set examples for the project page (docs/) and the README images.

Input: a prediction file written by the evaluation (npz with names, points [N,8192,6], kind [N,8192],
input_image [N,256,256,3]) and the exported test frames it was computed on (folders with points.npy).
Output:
  docs/assets/examples.js        window.EXAMPLES = [...]: per example the input image (PNG), the
                                 prediction and 8,192 ground-truth points (int16 positions, uint8 colours)
  docs/images/examples.png       README figure: input | prediction (camera view) | prediction (side) | truth (side)
  docs/images/example_<i>.png    the same, one row per example
  docs/images/examples_readme.png  the single-object rows (multi-object scenes are too small at README size)

    python tools/export_examples.py --pred preds.npz --frames data/test --csv per_frame_test.csv \
        --pick frame_0422:"single object" frame_0323:"three objects" ...
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def png_uri(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def render(xyz: np.ndarray, rgb: np.ndarray, centre: np.ndarray, yaw_deg: float, dist: float, size=256, r=2.0) -> np.ndarray:
    """Splat a point cloud (OpenCV camera frame) as seen from a camera orbiting `centre` about the vertical axis.
    yaw 0 = the original camera."""
    a = math.radians(yaw_deg)
    Ry = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]], np.float32)
    p = (xyz - centre) @ Ry.T
    p[:, 2] += dist
    f = size * 0.5 / math.tan(math.radians(25))
    ok = p[:, 2] > 0.1
    p, c = p[ok], rgb[ok]
    u, v = f * p[:, 0] / p[:, 2] + size / 2, f * p[:, 1] / p[:, 2] + size / 2
    img = np.full((size, size, 3), 246, np.uint8)
    zb = np.full((size, size), np.inf, np.float32)
    rr = int(math.ceil(r))
    order = np.argsort(-p[:, 2])
    for dy in range(-rr, rr + 1):
        for dx in range(-rr, rr + 1):
            if dx * dx + dy * dy > r * r:
                continue
            x, y = np.round(u + dx).astype(int), np.round(v + dy).astype(int)
            m = (x >= 0) & (y >= 0) & (x < size) & (y < size)
            idx = order[m[order]]
            xi, yi, zi = x[idx], y[idx], p[idx, 2]
            closer = zi < zb[yi, xi]
            # far-to-near order: later (nearer) writes win
            img[yi[closer], xi[closer]] = (np.clip(c[idx][closer], 0, 1) * 255).astype(np.uint8)
            zb[yi[closer], xi[closer]] = np.minimum(zb[yi[closer], xi[closer]], zi[closer])
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--frames", required=True, help="folder with the exported test frames")
    ap.add_argument("--csv", help="per-frame metrics (columns frame, <model>_f_hid, <model>_f_all)")
    ap.add_argument("--model", default="v5_2tb", help="column prefix in --csv")
    ap.add_argument("--pick", nargs="+", required=True, help="frame:caption")
    ap.add_argument("--out", default=str(ROOT / "docs"))
    a = ap.parse_args()
    Z = np.load(a.pred, allow_pickle=True)
    idx = {str(n): i for i, n in enumerate(Z["names"])}
    rows = {}
    if a.csv:
        with open(a.csv) as f:
            rows = {r["frame"]: r for r in csv.DictReader(f)}
    out, figs = [], []
    for item in a.pick:
        name, cap = item.split(":", 1)
        i = idx[name]
        pts, kind = Z["points"][i], Z["kind"][i]
        g = np.load(Path(a.frames) / name / "points.npy")
        g = g[np.random.default_rng(0).permutation(len(g))[:8192]]
        allp = np.concatenate([g[:, :3], pts[:, :3]])
        lo, hi = np.percentile(allp, 0.5, 0), np.percentile(allp, 99.5, 0)
        lo, hi = lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)
        scale = float((hi - lo).max())
        q = lambda x: np.clip(np.round((x - lo) / scale * 65535 - 32768), -32768, 32767).astype("<i2")
        u8 = lambda c: np.clip(np.round(c * 255), 0, 255).astype(np.uint8)
        centre = np.median(g[:, :3], 0)
        r = rows.get(name, {})
        fl = lambda k: round(float(r[k]), 3) if r.get(k) not in (None, "", "nan") else None
        out.append({"frame": name, "caption": cap, "objects": int(r.get("objects", 0) or 0),
                    "f_hid": fl(f"{a.model}_f_hid"), "f_all": fl(f"{a.model}_f_all"),
                    "lo": lo.tolist(), "scale": scale, "center": ((centre - lo) / scale * 65535 - 32768).tolist(),
                    "img": png_uri(Z["input_image"][i]),
                    "pred": {"xyz": b64(q(pts[:, :3])), "rgb": b64(u8(pts[:, 3:6])), "kind": b64(kind.astype(np.uint8))},
                    "gt": {"xyz": b64(q(g[:, :3])), "rgb": b64(u8(g[:, 3:6]))}})
        # static figure row
        ext = float((np.percentile(g[:, :3], 99, 0) - np.percentile(g[:, :3], 1, 0)).max()) / 2
        d_cam = float(np.median(g[:, 2]))
        side = ext * 2.9
        cells = [Z["input_image"][i],
                 render(pts[:, :3], pts[:, 3:6], np.array([0, 0, d_cam], np.float32), 0, d_cam),
                 render(pts[:, :3], pts[:, 3:6], centre, 90, side),
                 render(g[:, :3], g[:, 3:6], centre, 90, side)]
        figs.append(np.concatenate([np.pad(c, ((4, 4), (4, 4), (0, 0)), constant_values=255) for c in cells], 1))
    d = Path(a.out)
    (d / "assets").mkdir(parents=True, exist_ok=True)
    (d / "images").mkdir(parents=True, exist_ok=True)
    (d / "assets/examples.js").write_text("window.EXAMPLES = " + json.dumps(out) + ";\n")
    head = np.full((30, figs[0].shape[1], 3), 255, np.uint8)
    im = Image.fromarray(head); dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for k, t in enumerate(["input image", "prediction (camera view)", "prediction (side view)", "ground truth (side view)"]):
        dr.text((k * 264 + 10, 7), t, fill=(60, 60, 58), font=font)
    for k, f in enumerate(figs):
        Image.fromarray(np.concatenate([np.asarray(im), f], 0)).save(d / f"images/example_{k + 1}.png", optimize=True)
    Image.fromarray(np.concatenate([np.asarray(im)] + figs, 0)).save(d / "images/examples.png", optimize=True)
    good = [f for f, e in zip(figs, out) if e["caption"].lower().startswith("single")][:3]  # readable at README size
    Image.fromarray(np.concatenate([np.asarray(im)] + good, 0)).save(d / "images/examples_readme.png", optimize=True)
    print(f"{len(out)} examples -> {d / 'assets/examples.js'} ({(d / 'assets/examples.js').stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
