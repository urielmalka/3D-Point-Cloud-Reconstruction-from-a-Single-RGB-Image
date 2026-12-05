# 3D Point Cloud Reconstruction from a Single RGB Image

A deep learning model that looks at **one RGB image** and predicts a **colored 3D point cloud** of the scene: 8,192 points with position and color. It covers the surfaces the camera sees *and* the ones it cannot: the back, the sides and the parts hidden behind other objects.

**Project page with interactive 3D examples: <https://urielmalka.github.io/3D-Point-Cloud-Reconstruction-from-a-Single-RGB-Image/>**

![Examples: input image, predicted point cloud from the camera and from the side, and the true shape from the side](docs/images/examples_readme.png)

*Test images the model never saw during training. Columns: the input image; the predicted cloud from the input camera; the same cloud seen from 90° to the side; the true shape from the same side angle. The side views show the part the model had to imagine.*

## What the model does

| | |
|---|---|
| **Input** | one 256 × 256 RGB image (with camera noise) and the camera intrinsics |
| **Output** | 8,192 points, each `x y z r g b`, in the camera's coordinate frame |
| **Scenes** | 1–3 objects (12 shape types) on a ground plane, random size, color, pose and lighting |
| **Size** | 13.6 M parameters |

### How it works

The model splits the job in two. Points on surfaces the camera sees can be placed precisely from a predicted depth map. Points on hidden surfaces have to be inferred from what the object looks like.

```
RGB image + K ──► ResNet-18 encoder ──► feature pyramid (P2…P5, 128 ch)
                                            │
     P2 (64×64) ── depth head + mask head ──┼──► 4,096 visible points   (pixels lifted to 3D with depth and K)
     P2 (64×64) ── back-surface head ───────┼──► 2,048 back points      (same rays, at depth + predicted thickness)
     P4 tokens ── Transformer decoder ──────┼──► 2,048 hidden points    (512 learned queries, small patch each)
     image + P2 ── color head ──────────────┘    clean colors for every point
                                                 ──► 8,192 colored points
```

- **Visible surfaces (4,096 points):** depth and object-mask heads on the finest feature map. Foreground pixels are back-projected with the camera intrinsics.
- **Back surface (2,048 points):** a head predicts how thick the object is along each camera ray, so a point is placed where the ray leaves the object. This is what turns a flat "shell" into a solid shape.
- **Other hidden surfaces (2,048 points):** 512 learned queries attend to 16 × 16 image tokens in a 3-layer Transformer decoder. Each places a small patch of points on the sides, the underside and parts hidden behind other objects.
- **Color:** a small full-resolution head removes the camera noise. Every point, including the hidden ones, gets its own predicted RGB.

The [project page](https://urielmalka.github.io/3D-Point-Cloud-Reconstruction-from-a-Single-RGB-Image/#architecture) has a detailed diagram of the architecture.

### Training

- **Data:** a custom OpenGL simulator renders random scenes and provides exact labels: depth, object masks, points sampled on every surface, and the depth where each camera ray leaves the object. Scenes are rendered on the fly and streamed straight into training, so no image is ever seen twice and nothing is stored on disk. The final model saw about 4 million scenes.
- **Noise:** every input image gets realistic camera noise (read and shot noise). The targets stay clean, so the model learns to denoise colors as well.
- **Losses:** Chamfer distance on visible and hidden points, depth and mask losses, a color loss against the nearest true point, and a Smooth-L1 loss on thickness and back-surface depth. 3D losses are divided by each scene's median depth so near and far scenes count equally.
- **Hardware:** one RTX 5060 Ti (16 GB), about 75 scenes per second.

## Results

Measured on 512 fixed test scenes from a separate random seed, never used for training or for choosing checkpoints. F-score counts a point as correct when it lies within 2% of the scene's depth from the true surface.

| Test metric | Baseline (no back-surface head) | + back-surface head, 2 M scenes | **+ fine-tuning, 4 M scenes** |
|---|---|---|---|
| Hidden-surface F-score ↑ | 0.523 | 0.637 | **0.673** |
| Visible-surface F-score ↑ | 0.478 | 0.597 | **0.636** |
| Whole-cloud F-score ↑ | 0.606 | 0.689 | **0.720** |
| Chamfer distance ↓ | 0.461 | 0.390 | **0.359** |
| Side-view coverage (90°) ↑ | 0.748 | 0.821 | **0.832** |
| Object thickness error ↓ | 0.502 | 0.314 | **0.279** |
| Front depth error ↓ | 0.658 | 0.519 | **0.476** |
| Colour error (0–255) ↓ | 3.20 | 2.89 | **2.81** |

- **Every metric improves** from the baseline to the final model. Fine-tuning on 2 M more scenes adds +0.037 hidden-surface F-score (95% confidence interval +0.026 to +0.049).
- **Thickness:** the back-surface head is what fixes the flat-shell problem. In single-object scenes the final model's per-object thickness error is 0.107, against 0.286 for the baseline.
- **Thickness error** is the per-object |predicted ÷ true front-to-back extent − 1|. **Side-view coverage** is the share of the true silhouette covered when the cloud is viewed from 90° to the side.
- The [project page](https://urielmalka.github.io/3D-Point-Cloud-Reconstruction-from-a-Single-RGB-Image/#examples) has interactive 3D examples, including failure cases.

## Pretrained model

`model/USee3D.pt` (55 MB) is the final model, **USee3D**, from the results table. It was trained on 2 M + 2 M streamed scenes and has 13.6 M parameters. The network definition is in `model/2dTo3dModel.py`.

```bash
pip install -r requirements.txt
python predict.py my_image.png            # writes my_image.ply: 8,192 colored points
python predict.py my_image.png --out cloud.ply --fov 50 --device cuda
```

- **Input:** any image. It is center-cropped to a square and resized to 256 × 256. `--fov` is the camera's vertical field of view (50° in training).
- **Output:** a PLY point cloud in the camera frame (+x right, +y down, +z forward). Each point has its predicted color and a `kind` property: 0 = visible surface, 2 = back surface, 1 = other hidden surfaces. It opens in MeshLab, CloudCompare or Blender.
- **Expectations:** the model was trained only on simulator renders of simple shapes on a ground plane. It works on images like the ones above, but not on real photos, and shapes outside the 12 training types come out much worse.

To use it in Python:

```python
from predict import load_model, load_image
import torch, math
model = load_model("model/USee3D.pt", torch.device("cpu"))
f = 128 / math.tan(math.radians(25))                       # 50° vertical field of view
K = torch.tensor([[[f, 0, 128], [0, f, 128], [0, 0, 1]]])
points = model(load_image("my_image.png"), K)[0]           # [8192, 6] = x y z r g b
```

## Interactive scene viewer

`tools/scene_viewer.py` is a desktop app for trying the model on scenes you build yourself.

![The scene viewer: a 2D map of the scene, the rendered input image with scores, and the predicted 3D point cloud](docs/images/viewer.png)

1. **Build a scene** on the 2D map (a top view of the ground). Pick a shape and click to add it. Drag objects to move them; select one to change its shape, size, color, rotation or height. Right-click or press Delete to remove it. Drag the camera icon to choose the viewing direction, and use the sliders for camera elevation, distance and lighting. **Random** makes a scene like the training data.
2. **Press Run** (or Ctrl+Enter). The scene is rendered by the training simulator, with the same camera noise, and passed through the network. This takes about 2 seconds.
3. **Inspect the result.** The middle pane shows the image the network saw (or the clean render, the predicted mask or the predicted depth) and scores against the true 3D shape. The right pane shows the predicted point cloud: drag to rotate, scroll to zoom, shift-drag to pan. **Camera** matches the input view and **Side** shows the thickness. You can color points by predicted RGB or by point type (visible / back / hidden) and overlay the true shape in grey.

The window opens at 50% × 50% of the screen. Drag the dividers between the panes, maximize the window, or press **F11** (⌃⌘F on macOS) or **Full screen** for full screen; every pane scales with the window.

### Running it

The viewer is a front end. Rendering and inference happen in a back end (`tools/scene_worker.py`) that needs the scene simulator and the training code, which are not part of this repository, plus a checkpoint such as `model/USee3D.pt`. The back end can run on a GPU server, with the GUI on your own computer:

```bash
# GUI on this computer, back end on a server over ssh
bash tools/run_viewer.sh --host user@gpu-server --remote-dir ~/2d-to-3d-model

# everything on one machine
bash tools/run_viewer.sh --python /path/to/python-with-torch --project /path/to/2d-to-3d-model
```

`run_viewer.sh` creates `tools/.venv` with the GUI packages (`PyQt6`, `pyqtgraph`, `PyOpenGL`, `numpy`) on first use. The back-end folder must contain `model/` (the network and `train.py`), the built simulator (`simulation/build/sim`) and a checkpoint (`model/*.pt`, or period checkpoints under `runs/`), plus a copy of `tools/scene_worker.py`. The **Network** menu lists the available checkpoints, best first.

## Repository layout

```
model/USee3D.pt           pretrained model (55 MB)
model/2dTo3dModel.py      network definition
predict.py                image -> colored point cloud (.ply)
requirements.txt          dependencies of predict.py
tools/
  scene_viewer.py         interactive viewer (PyQt6 + pyqtgraph)
  scene_worker.py         its back end: render a scene, run the network, return points as JSON
  run_viewer.sh           launcher (creates tools/.venv on first use)
  requirements-viewer.txt GUI dependencies
  export_examples.py      builds the project page's examples and the README figure from test predictions
  make_results_js.py      builds the project page's results table from evaluation summaries
docs/                     the GitHub Pages project page (index.html + assets)
```

## Limitations

- **Synthetic scenes only:** simple shapes on a ground plane, rendered by the simulator. The model has not been trained or tested on real photos.
- **Whole-object depth errors:** when the model misjudges how far away an object is, the whole object shifts, back included. This is the main remaining source of error, especially in scenes with several objects.
- **Crowded scenes are harder:** small, distant or partly hidden objects get fewer points and less accurate backs.
