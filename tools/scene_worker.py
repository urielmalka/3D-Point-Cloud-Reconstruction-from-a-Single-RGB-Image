"""Back end of the interactive scene viewer (tools/scene_viewer.py).

Started by the viewer, on this computer or on a GPU server over ssh. It needs the project folder with the
model code, the built simulator and a checkpoint (--project DIR, default: the folder above this file). Reads one JSON
request per line on stdin:
    {"scene": "<scene text, see sim --scene>", "ckpt": "<optional checkpoint path>", "device": "auto|cpu|cuda"}
renders it with the simulator (sim --scene, the same renderer as training), runs the
network exactly as at test time (train.FrameDataset with the fixed per-frame sensor noise, train.evaluate),
and writes one JSON reply per line on stdout with base64 arrays.
    {"cmd": "checkpoints"} lists the available checkpoints: checkpoints/*.pt (best.pt first), plus the
    period checkpoints of training runs under runs/ with their dev hidden-point F from the train log.
Nothing is written outside a temporary folder that is deleted after every request.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# The project folder holds model/ (train.py, 2dTo3dModel.py), simulation/ (the built simulator), checkpoints/
# and runs/. Default: the folder above tools/; override with --project DIR.
ROOT = Path(sys.argv[sys.argv.index("--project") + 1]).expanduser().resolve() if "--project" in sys.argv \
    else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
_stdout = sys.stdout
sys.stdout = sys.stderr  # library prints must not corrupt the reply channel
import numpy as np  # noqa: E402
import torch  # noqa: E402
import train as T  # noqa: E402  (model/train.py: dataset, model loading and the evaluation pipeline)

SIM = next((p for p in (ROOT / "simulation/build_tools/sim", ROOT / "simulation/build/sim") if p.exists()),
           ROOT / "simulation/build/sim")
RUNS = ROOT / "runs/v1_simple_v5"
KIND_VIS, KIND_FREE, KIND_ANCHOR, KIND_FILL = 0, 1, 2, 3


def load_model(ckpt: Path, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    a = ck["args"]
    model = T.TwoDTo3DModel(depth_scale=float(a["depth_scale"]), subpixel_fill=a["subpixel_fill"] == "True",
                            color_head=a.get("color_head") == "True", back_head=a.get("back_head") == "True",
                            num_back_anchors=int(a.get("num_back_anchors", 2048))).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def checkpoints() -> list[dict]:
    """Available checkpoints, best first."""
    out = []
    for ck in sorted((ROOT / "checkpoints").glob("*.pt"), key=lambda p: (p.name != "best.pt", p.name)):
        out.append({"path": str(ck), "label": f"checkpoints/{ck.name}", "dev_f_hid": None})
    runs = []  # training runs: dev hidden-point F on the 256 dev frames from the train log
    for d in sorted(RUNS.glob("*")) if RUNS.exists() else []:
        log = d / "train.log"
        if not log.exists():
            continue
        fh = {int(m.group(1)): float(m.group(3)) for m in
              re.finditer(r"eval\s+(\d+) \(step (\d+)\).*?Fhid ([0-9.]+)", log.read_text(errors="ignore"))}
        for ck in sorted(d.glob("checkpoint_period*.pt")):
            p = int(ck.stem[-2:])
            if p in fh:
                runs.append({"path": str(ck), "label": f"{d.name} period {p:02d}", "dev_f_hid": fh[p]})
    runs.sort(key=lambda c: -c["dev_f_hid"])
    return out + runs


_models: dict = {}


def pick_device(req: str) -> torch.device:
    if req == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if req == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if req == "cuda":
        return torch.device("cuda")
    free, _ = torch.cuda.mem_get_info()
    return torch.device("cuda" if free > 2.5e9 else "cpu")  # training may be using the GPU


def run(req: dict) -> dict:
    t0 = time.time()
    cks = checkpoints()
    if not req.get("ckpt") and not cks:
        return {"ok": False, "error": "no checkpoint found: put a trained model at checkpoints/best.pt"}
    ck = req.get("ckpt") or cks[0]["path"]
    dev = pick_device(req.get("device", "auto"))
    key = (ck, str(dev))
    if key not in _models:
        _models.clear()
        _models[key] = load_model(Path(ck), dev)
    model, meta = _models[key]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "scene.txt").write_text(req["scene"])
        frame = td / "frames" / "frame_0000"
        cmd = [str(SIM), "--scene", str(td / "scene.txt"), "--export", str(frame), "--points", "16384", "--shadow", "2048"]
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
            cmd = ["xvfb-run", "-a", "-s", "-screen 0 640x480x24"] + cmd  # headless server
        if not SIM.exists():
            return {"ok": False, "error": f"simulator not built: {SIM}\nbuild it with: bash simulation/build_and_run.sh"}
        r = subprocess.run(cmd,
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            return {"ok": False, "error": (r.stderr or r.stdout)[-2000:]}
        t1 = time.time()
        noise = "fixed" if meta["args"].get("noise") == "True" else None
        ds = T.FrameDataset([frame], full_points=True, noise=noise)
        loader = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=T.collate)
        with torch.no_grad():
            res = T.evaluate(model, loader, dev, keep=1)
        p = res["preds"][0]
        hk = p["hidden_kind"]
        kind = np.zeros(len(p["points"]), np.int8)
        kind[4096:] = KIND_FREE if hk is None else np.select([hk == 1, hk == 2], [KIND_ANCHOR, KIND_FILL], KIND_FREE)
        gt = np.load(frame / "points.npy").astype(np.float32)
        row = res["frames"][0]
        return {"ok": True, "ckpt": f"{ck} (period {meta['epoch']}, step {meta['step']})", "device": str(dev),
                "t_render": round(t1 - t0, 2), "t_model": round(time.time() - t1, 2),
                "metrics": {k: row[k] for k in ("f_hid", "f_vis", "f_all", "cd_all", "mask_iou", "front_mae", "back_mae")},
                "input": b64(p["in_image"]), "clean": b64(p["gt_image"]),
                "points": b64(p["points"].astype(np.float32)), "n": int(len(p["points"])), "kind": b64(kind),
                "gt": b64(gt), "n_gt": int(len(gt)),
                "mask_prob": b64((p["mask_prob"] * 255).astype(np.uint8)), "depth": b64(p["depth"].astype(np.float32))}


def main() -> None:
    _stdout.write(json.dumps({"ok": True, "ready": True}) + "\n")
    _stdout.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            rep = {"ok": True, "checkpoints": checkpoints()} if req.get("cmd") == "checkpoints" else run(req)
        except Exception as e:  # report and keep serving
            import traceback
            rep = {"ok": False, "error": f"{e}\n{traceback.format_exc()[-1500:]}"}
        _stdout.write(json.dumps(rep, default=float) + "\n")
        _stdout.flush()


if __name__ == "__main__":
    main()
