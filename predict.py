"""Reconstruct a colored 3D point cloud from one RGB image with the pretrained model.

    python predict.py image.png                      # writes image.ply (8,192 colored points)
    python predict.py image.png --out cloud.ply --fov 50 --device cuda

The model was trained on 256 x 256 renders from its simulator (simple shapes on a ground plane,
camera with a 50 degree vertical field of view). Other images are resized (center-cropped to a square
first); results on real photos are not expected to be good.
Output: PLY in the camera frame (OpenCV convention: +x right, +y down, +z forward), with a
per-point `kind` property: 0 = visible surface, 1 = other hidden surfaces, 2 = back surface.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent


def load_model(ckpt: Path, device: torch.device):
    spec = importlib.util.spec_from_file_location("model_def", ROOT / "model" / "2dTo3dModel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    a = ck["args"]
    model = mod.TwoDTo3DModel(depth_scale=float(a["depth_scale"]), subpixel_fill=a["subpixel_fill"] == "True",
                              color_head=a.get("color_head") == "True", back_head=a.get("back_head") == "True",
                              num_back_anchors=int(a.get("num_back_anchors", 2048))).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()


def load_image(path: Path) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    l, t = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((l, t, l + s, t + s)).resize((256, 256), Image.BICUBIC)
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255).unsqueeze(0)


def write_ply(path: Path, pts: np.ndarray, kind: np.ndarray) -> None:
    rgb = np.clip(np.round(pts[:, 3:6] * 255), 0, 255).astype(np.uint8)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n"
                f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar kind\nend_header\n")
        for p, c, k in zip(pts, rgb, kind):
            f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]} {k}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, help="output .ply (default: next to the image)")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "best.pt")
    ap.add_argument("--fov", type=float, default=50.0, help="vertical field of view of the camera, degrees")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model = load_model(a.ckpt, dev)
    img = load_image(a.image).to(dev)
    f = 128.0 / math.tan(math.radians(a.fov) / 2)
    K = torch.tensor([[[f, 0, 128.0], [0, f, 128.0], [0, 0, 1]]], device=dev)
    with torch.no_grad():
        pts, aux = model(img, K, return_aux=True)
    pts = pts[0].cpu().numpy()
    kind = np.zeros(len(pts), np.uint8)
    if "hidden_kind" in aux:  # hidden block: back-surface anchors (1) / fill (2) / free points (0)
        hk = aux["hidden_kind"][0].cpu().numpy()
        kind[4096:] = np.select([hk == 1, hk == 2], [2, 1], 1)
    else:
        kind[4096:] = 1
    out = a.out or a.image.with_suffix(".ply")
    write_ply(out, pts, kind)
    print(f"{len(pts)} points -> {out}  (visible {int((kind == 0).sum())}, back {int((kind == 2).sum())}, "
          f"other hidden {int((kind == 1).sum())})")


if __name__ == "__main__":
    main()
