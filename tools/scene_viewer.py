"""Interactive scene viewer: place objects on a 2D map, press Run, see the network's 3D output.

Left:   top-down map of the ground. Pick a shape and click to add it; drag to move; select to edit
        (size, colour, height, rotation); Delete removes. Drag the camera icon to orbit.
Middle: the rendered input image (what the network sees, with the same sensor noise as at test time).
Right:  the predicted point cloud in 3D (drag to rotate, scroll to zoom), optionally with ground truth.

Rendering and inference run in tools/scene_worker.py, with the same simulator and test-time pipeline as
the evaluation: on this machine by default, or on a GPU server over ssh.
    python tools/scene_viewer.py --host user@gpu-server --remote-dir ~/2d-to-3d-model   # network on a server
    python tools/scene_viewer.py --python /path/to/python --project /path/to/2d-to-3d-model   # on this computer
The window opens at 50% x 50% of the screen; drag the dividers, maximise, or press F11 for full screen.
"""
from __future__ import annotations

import argparse
import base64
import colorsys
import json
import math
import random
import shlex
import sys
from pathlib import Path

import numpy as np
import pyqtgraph.opengl as gl
from PyQt6 import QtCore, QtGui, QtWidgets

SHAPES = ["CUBE", "SPHERE", "CYLINDER", "CONE", "TORUS", "PYRAMID", "TETRAHEDRON", "OCTAHEDRON",
          "ICOSAHEDRON", "CAPSULE", "DIAMOND", "STAR"]
ROOT = Path(__file__).resolve().parents[1]
MAP_HALF = 7.0          # map shows x, z in [-7, 7]
PX = 40.0               # pixels per scene unit on the map
CAM_RING = 6.3          # the camera icon sits on this ring around the objects' centre (display only)
KIND_COL = {0: (0.16, 0.44, 0.86), 1: (0.55, 0.35, 0.75), 2: (0.93, 0.55, 0.13), 3: (0.96, 0.75, 0.35)}
KIND_NAME = {0: "visible", 1: "free hidden", 2: "back anchor", 3: "anchor fill"}


def rand_color() -> QtGui.QColor:
    r, g, b = colorsys.hsv_to_rgb(random.random(), random.uniform(0.45, 0.9), random.uniform(0.65, 0.98))
    return QtGui.QColor.fromRgbF(r, g, b)


# ------------------------------------------------------------------ 2D map --

class ObjItem(QtWidgets.QGraphicsEllipseItem):
    """One object on the map: a disc of radius = size (scene units)."""

    def __init__(self, viewer: "MainWindow", shape: str, x: float, z: float, size: float, color: QtGui.QColor):
        super().__init__()
        self.viewer, self.shape, self.size_, self.color = viewer, shape, size, color
        self.height, self.yaw = 0.0, 0.0
        self.setFlags(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
                      QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
                      QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setPos(x * PX, z * PX)
        self.label = QtWidgets.QGraphicsSimpleTextItem(self)
        self.refresh()

    def refresh(self) -> None:
        r = self.size_ * PX
        self.setRect(-r, -r, 2 * r, 2 * r)
        self.setBrush(QtGui.QBrush(self.color))
        pen = QtGui.QPen(QtGui.QColor("#1d1d1b"), 3 if self.isSelected() else 1)
        pen.setStyle(QtCore.Qt.PenStyle.DashLine if self.height > 0 else QtCore.Qt.PenStyle.SolidLine)
        self.setPen(pen)
        self.label.setText(self.shape.title() + (f"\n↑{self.height:.1f}" if self.height > 0 else ""))
        f = self.label.font(); f.setPointSize(9); self.label.setFont(f)
        br = self.label.boundingRect()
        self.label.setPos(-br.width() / 2, -br.height() / 2)

    def xz(self) -> tuple[float, float]:
        return self.pos().x() / PX, self.pos().y() / PX

    def itemChange(self, change, value):
        if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            p = value
            lim = MAP_HALF * PX
            return QtCore.QPointF(min(max(p.x(), -lim), lim), min(max(p.y(), -lim), lim))
        if change in (QtWidgets.QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged,
                      QtWidgets.QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged):
            QtCore.QTimer.singleShot(0, self.viewer.scene_changed)
        return super().itemChange(change, value)


class CamItem(QtWidgets.QGraphicsPolygonItem):
    def __init__(self, viewer: "MainWindow"):
        super().__init__(QtGui.QPolygonF([QtCore.QPointF(-12, -9), QtCore.QPointF(12, -9),
                                          QtCore.QPointF(12, 9), QtCore.QPointF(-12, 9)]))
        self.viewer = viewer
        self.setBrush(QtGui.QBrush(QtGui.QColor("#2a2a28")))
        self.setZValue(10)
        self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Camera: drag around to orbit")

    def mousePressEvent(self, e):
        e.accept()

    def mouseMoveEvent(self, e):
        cx, cz = self.viewer.centre()
        p = e.scenePos()
        self.viewer.cam_yaw = math.degrees(math.atan2(p.y() / PX - cz, p.x() / PX - cx)) % 360
        self.viewer.scene_changed()


class MapView(QtWidgets.QGraphicsView):
    def __init__(self, viewer: "MainWindow"):
        self.gs = QtWidgets.QGraphicsScene(-MAP_HALF * PX - 30, -MAP_HALF * PX - 30, 2 * MAP_HALF * PX + 60, 2 * MAP_HALF * PX + 60)
        super().__init__(self.gs)
        self.viewer = viewer
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.setMinimumSize(200, 160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.setBackgroundBrush(QtGui.QColor("#efeee9"))
        grid = QtGui.QPen(QtGui.QColor("#d6d4cc"), 1)
        for i in range(-int(MAP_HALF), int(MAP_HALF) + 1):
            self.gs.addLine(i * PX, -MAP_HALF * PX, i * PX, MAP_HALF * PX, grid)
            self.gs.addLine(-MAP_HALF * PX, i * PX, MAP_HALF * PX, i * PX, grid)
        ax = QtGui.QPen(QtGui.QColor("#a9a69b"), 1.5)
        self.gs.addLine(0, -MAP_HALF * PX, 0, MAP_HALF * PX, ax)
        self.gs.addLine(-MAP_HALF * PX, 0, MAP_HALF * PX, 0, ax)
        t = self.gs.addSimpleText("top view of the ground · 1 square = 1 unit")
        t.setBrush(QtGui.QColor("#8a877d")); t.setPos(-MAP_HALF * PX, MAP_HALF * PX + 6)
        self.ray = self.gs.addLine(0, 0, 0, 0, QtGui.QPen(QtGui.QColor("#2a2a28"), 1.5, QtCore.Qt.PenStyle.DashLine))
        self.fov = [self.gs.addLine(0, 0, 0, 0, QtGui.QPen(QtGui.QColor("#8a877d"), 1)) for _ in range(2)]
        self.cam = CamItem(viewer)
        self.gs.addItem(self.cam)

    def mousePressEvent(self, e):
        item = self.itemAt(e.position().toPoint())
        if item is None and e.button() == QtCore.Qt.MouseButton.LeftButton:
            p = self.mapToScene(e.position().toPoint())
            self.viewer.add_object(p.x() / PX, p.y() / PX)
            return
        if e.button() == QtCore.Qt.MouseButton.RightButton:
            while item is not None and not isinstance(item, ObjItem):
                item = item.parentItem()
            if isinstance(item, ObjItem):
                self.viewer.remove_object(item)
            return
        super().mousePressEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fitInView(self.gs.sceneRect(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)

    def showEvent(self, e):
        super().showEvent(e)
        QtCore.QTimer.singleShot(0, lambda: self.fitInView(self.gs.sceneRect(), QtCore.Qt.AspectRatioMode.KeepAspectRatio))


class ScaledImage(QtWidgets.QLabel):
    """Square image that scales with the window (pixel-exact, no smoothing)."""

    def __init__(self, text: str):
        super().__init__(text)
        self.pm = None
        self.setMinimumSize(120, 120)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

    def set_image(self, pm: QtGui.QPixmap) -> None:
        self.pm = pm
        self.setStyleSheet("background:transparent")
        self._fit()

    def resizeEvent(self, e):
        self._fit()
        super().resizeEvent(e)

    def _fit(self) -> None:
        if self.pm is not None:
            n = max(16, min(self.width(), self.height()))
            self.setPixmap(self.pm.scaled(n, n, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                          QtCore.Qt.TransformationMode.FastTransformation))


class View3D(gl.GLViewWidget):
    """pyqtgraph's fov is horizontal; keep a constant 50° *vertical* field of view (= the input camera's)
    whatever the pane's shape, so the camera view frames like the input image."""
    VFOV = 50.0

    def resizeGL(self, w, h):
        self.opts["fov"] = math.degrees(2 * math.atan(math.tan(math.radians(self.VFOV / 2)) * max(w, 1) / max(h, 1)))
        super().resizeGL(w, h)


# ------------------------------------------------------------------ worker --

class Worker(QtCore.QObject):
    """Keeps tools/scene_worker.py running (locally or over ssh); one JSON line per request/reply."""
    reply = QtCore.pyqtSignal(dict)
    status = QtCore.pyqtSignal(str)

    def __init__(self, cmd: list[str], where: str):
        super().__init__()
        self.cmd, self.where, self.buf, self.proc = cmd, where, b"", None

    def start(self) -> None:
        if self.proc is not None:
            self.stop()
        self.buf = b""
        self.proc = QtCore.QProcess(self)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(lambda *_: self.status.emit("the worker stopped: press Reconnect"))
        self.proc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.SeparateChannels)
        self.proc.readyReadStandardError.connect(lambda: self.proc and self.proc.readAllStandardError())  # drain
        self.proc.start(self.cmd[0], self.cmd[1:])
        self.status.emit(f"starting the worker ({self.where}) …")

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.finished.disconnect()
            self.proc.kill(); self.proc.waitForFinished(2000)
            self.proc = None

    def send(self, req: dict) -> None:
        if self.proc is None or self.proc.state() != QtCore.QProcess.ProcessState.Running:
            self.start()
        self.proc.write((json.dumps(req) + "\n").encode())

    def _read(self) -> None:
        self.buf += bytes(self.proc.readAllStandardOutput())
        while b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            try:
                self.reply.emit(json.loads(line))
            except json.JSONDecodeError:
                pass


def dec(s: str, dtype, shape) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=dtype).reshape(shape)


# -------------------------------------------------------------------- main --

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, worker_cmd: list[str], where: str):
        super().__init__()
        self.setWindowTitle("2D → 3D scene viewer")
        self.objs: list[ObjItem] = []
        self.cam_yaw, self.result, self.busy = 60.0, None, False

        # ---- left: map + controls
        self.map = MapView(self)
        self.shape_box = QtWidgets.QComboBox(); self.shape_box.addItems([s.title() for s in SHAPES])
        rnd = QtWidgets.QPushButton("Random"); rnd.clicked.connect(self.random_scene)
        clr = QtWidgets.QPushButton("Clear"); clr.clicked.connect(self.clear)
        top = QtWidgets.QGridLayout()
        top.addWidget(QtWidgets.QLabel("Add shape:"), 0, 0); top.addWidget(self.shape_box, 0, 1, 1, 2)
        top.addWidget(rnd, 1, 1); top.addWidget(clr, 1, 2)

        def slider(lo, hi, val, scale, fmt, cb):
            s = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); s.setRange(int(lo * scale), int(hi * scale)); s.setValue(int(val * scale))
            lab = QtWidgets.QLabel(fmt.format(val)); lab.setMinimumWidth(48)
            s.valueChanged.connect(lambda v: (lab.setText(fmt.format(v / scale)), cb(v / scale)))
            return s, lab

        self.sel_box = QtWidgets.QGroupBox("Selected object")
        self.sel_box.setToolTip("Right-click an object or press Delete to remove it")
        g = QtWidgets.QGridLayout(self.sel_box)
        self.sel_shape = QtWidgets.QComboBox(); self.sel_shape.addItems([s.title() for s in SHAPES])
        self.sel_shape.currentIndexChanged.connect(lambda i: self._edit(shape=SHAPES[i]))
        self.sel_size, l1 = slider(0.45, 1.7, 1.0, 100, "{:.2f}", lambda v: self._edit(size=v))
        self.sel_h, l2 = slider(0, 5, 0, 10, "{:.1f}", lambda v: self._edit(height=v))
        self.sel_yaw, l3 = slider(0, 360, 0, 1, "{:.0f}°", lambda v: self._edit(yaw=v))
        self.sel_col = QtWidgets.QPushButton("Colour…"); self.sel_col.clicked.connect(self._pick_color)
        for r, (name, w, l) in enumerate([("Shape", self.sel_shape, None), ("Size", self.sel_size, l1),
                                          ("Height (0 = on ground)", self.sel_h, l2), ("Rotation", self.sel_yaw, l3)]):
            g.addWidget(QtWidgets.QLabel(name), r, 0); g.addWidget(w, r, 1)
            if l: g.addWidget(l, r, 2)
        g.addWidget(self.sel_col, 4, 1)
        self.sel_box.setEnabled(False)

        cam = QtWidgets.QGroupBox("Camera and light")
        g2 = QtWidgets.QGridLayout(cam)
        self.pitch, lp = slider(5, 60, 30, 1, "{:.0f}°", lambda v: self.scene_changed())
        self.distf, ld = slider(1.0, 1.6, 1.25, 100, "×{:.2f}", lambda v: self.scene_changed())
        self.sunset, ls = slider(0, 1, 0.2, 100, "{:.2f}", lambda v: None)
        self.sun_az, la = slider(0, 360, 40, 1, "{:.0f}°", lambda v: None)
        for r, (name, w, l) in enumerate([("Camera elevation", self.pitch, lp), ("Camera distance", self.distf, ld),
                                          ("Sunset (0 = day)", self.sunset, ls), ("Sun direction", self.sun_az, la)]):
            g2.addWidget(QtWidgets.QLabel(name), r, 0); g2.addWidget(w, r, 1); g2.addWidget(l, r, 2)

        self.ckpt_box = QtWidgets.QComboBox(); self.ckpt_box.setMinimumContentsLength(18)
        self.ckpt_box.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.run_btn = QtWidgets.QPushButton("▶  Run"); self.run_btn.setMinimumHeight(40)
        f = self.run_btn.font(); f.setPointSize(15); f.setBold(True); self.run_btn.setFont(f)
        self.run_btn.clicked.connect(self.run)
        rec = QtWidgets.QPushButton("Reconnect"); rec.clicked.connect(self.connect_worker)
        net = QtWidgets.QHBoxLayout(); net.addWidget(QtWidgets.QLabel("Network:")); net.addWidget(self.ckpt_box, 1); net.addWidget(rec)

        left = QtWidgets.QVBoxLayout()
        left.addLayout(top); left.addWidget(self.map, 1); left.addWidget(self.sel_box); left.addWidget(cam)
        left.addLayout(net); left.addWidget(self.run_btn)
        lw = QtWidgets.QWidget(); lw.setLayout(left)
        lsa = QtWidgets.QScrollArea(); lsa.setWidget(lw); lsa.setWidgetResizable(True)
        lsa.setFrameShape(QtWidgets.QFrame.Shape.NoFrame); lsa.setMinimumWidth(160)
        lw.setMinimumWidth(260)

        # ---- middle: input image + info
        self.img = ScaledImage("Press Run")
        self.img.setStyleSheet("background:#e6e5df;border-radius:8px;color:#8a877d")
        self.img_mode = QtWidgets.QComboBox(); self.img_mode.addItems(["Network input (noisy)", "Clean render", "Predicted mask", "Predicted depth"])
        self.img_mode.currentIndexChanged.connect(self.show_image)
        self.info = QtWidgets.QLabel(""); self.info.setWordWrap(True); self.info.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.info.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        mid = QtWidgets.QVBoxLayout(); mid.addWidget(self.img_mode); mid.addWidget(self.img, 3); mid.addWidget(self.info, 1)
        mw0 = QtWidgets.QWidget(); mw0.setLayout(mid)
        mw = QtWidgets.QScrollArea(); mw.setWidget(mw0); mw.setWidgetResizable(True)
        mw.setFrameShape(QtWidgets.QFrame.Shape.NoFrame); mw.setMinimumWidth(140)

        # ---- right: 3D
        self.view = View3D(); self.view.setBackgroundColor((246, 246, 244)); self.view.setMinimumSize(160, 160)
        self.pred_item = gl.GLScatterPlotItem(pxMode=True); self.pred_item.setGLOptions("opaque")
        self.gt_item = gl.GLScatterPlotItem(pxMode=True); self.gt_item.setGLOptions("opaque")
        self.view.addItem(self.gt_item); self.view.addItem(self.pred_item)
        self.color_mode = QtWidgets.QComboBox(); self.color_mode.addItems(["RGB colour", "Point type"])
        self.show_pred = QtWidgets.QCheckBox("Prediction"); self.show_pred.setChecked(True)
        self.show_gt = QtWidgets.QCheckBox("Truth (grey)")
        self.psize = QtWidgets.QSpinBox(); self.psize.setRange(1, 10); self.psize.setValue(3); self.psize.setPrefix("point ")
        reset = QtWidgets.QPushButton("Camera"); reset.clicked.connect(self.reset_view)
        side = QtWidgets.QPushButton("Side"); side.clicked.connect(lambda: self.reset_view(side=True))
        self.fs_btn = QtWidgets.QPushButton("⛶ Full screen"); self.fs_btn.clicked.connect(self.toggle_full_screen)
        for w in (self.color_mode, self.show_pred, self.show_gt, self.psize):
            (w.currentIndexChanged if isinstance(w, QtWidgets.QComboBox) else w.toggled if isinstance(w, QtWidgets.QCheckBox) else w.valueChanged).connect(self.show_cloud)
        tb = QtWidgets.QVBoxLayout(); r1, r2 = QtWidgets.QHBoxLayout(), QtWidgets.QHBoxLayout()
        for w in (self.color_mode, self.show_pred, self.show_gt, self.psize): r1.addWidget(w)
        r1.addStretch()
        for w in (reset, side): r2.addWidget(w)
        r2.addStretch(); r2.addWidget(self.fs_btn)
        tb.addLayout(r1); tb.addLayout(r2)
        tbw = QtWidgets.QWidget(); tbw.setLayout(tb); tb.setContentsMargins(0, 0, 0, 0)
        tbs = QtWidgets.QScrollArea(); tbs.setWidget(tbw); tbs.setWidgetResizable(True)
        tbs.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        tbs.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tbs.setFixedHeight(tbw.sizeHint().height() + 14)
        self.legend = QtWidgets.QLabel(""); self.legend.setTextFormat(QtCore.Qt.TextFormat.RichText); self.legend.setWordWrap(True)
        right = QtWidgets.QVBoxLayout(); right.addWidget(tbs); right.addWidget(self.view, 1); right.addWidget(self.legend)
        rw = QtWidgets.QWidget(); rw.setLayout(right)

        # three panes with draggable dividers; they all grow with the window (full screen included)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        for wdg, k in ((lsa, 4), (mw, 3), (rw, 5)):
            split.addWidget(wdg); split.setStretchFactor(split.count() - 1, k)
        split.setChildrenCollapsible(False)
        self.setCentralWidget(split)
        QtCore.QTimer.singleShot(0, lambda: split.setSizes([4000, 3000, 5000]))
        self.statusBar().showMessage("")
        QtGui.QShortcut(QtGui.QKeySequence.StandardKey.Delete, self, self.delete_selected)
        QtGui.QShortcut(QtGui.QKeySequence("Backspace"), self, self.delete_selected)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Return"), self, self.run)
        QtGui.QShortcut(QtGui.QKeySequence("F11"), self, self.toggle_full_screen)
        QtGui.QShortcut(QtGui.QKeySequence.StandardKey.FullScreen, self, self.toggle_full_screen)
        QtGui.QShortcut(QtGui.QKeySequence("Escape"), self, lambda: self.isFullScreen() and self.toggle_full_screen())

        self.worker = Worker(worker_cmd, where)
        self.worker.reply.connect(self.on_reply)
        self.worker.status.connect(self.statusBar().showMessage)
        self.connect_worker()
        self.map.gs.selectionChanged.connect(self.selection_changed)
        self.random_scene()

    def toggle_full_screen(self):
        if self.isFullScreen():
            self.showNormal(); self.fs_btn.setText("⛶ Full screen")
        else:
            self.showFullScreen(); self.fs_btn.setText("Exit full screen")

    def closeEvent(self, e):
        self.worker.stop()
        super().closeEvent(e)

    # ---- scene editing
    def add_object(self, x, z, shape=None, size=None, color=None, height=0.0, yaw=None):
        o = ObjItem(self, shape or SHAPES[self.shape_box.currentIndex()], x, z, size or round(random.uniform(0.7, 1.4), 2),
                    color or rand_color())
        o.height, o.yaw = height, random.uniform(0, 360) if yaw is None else yaw
        o.refresh()
        self.map.gs.addItem(o); self.objs.append(o)
        self.map.gs.clearSelection(); o.setSelected(True)
        self.scene_changed()

    def remove_object(self, o):
        self.map.gs.removeItem(o); self.objs.remove(o); self.scene_changed()

    def delete_selected(self):
        for o in [o for o in self.objs if o.isSelected()]:
            self.remove_object(o)

    def clear(self):
        for o in list(self.objs):
            self.map.gs.removeItem(o)
        self.objs.clear(); self.scene_changed()

    def random_scene(self):
        """1-3 objects placed like the training generator (sizes 0.45-1.7, no overlap, 45% floating)."""
        self.clear()
        n = random.randint(1, 3)
        area = 2.5 + 1.2 * n
        placed = []
        for _ in range(n):
            size = random.uniform(0.45, 1.7)
            for _ in range(300):
                x, z = random.uniform(-area, area), random.uniform(-area, area)
                if all(math.hypot(x - a, z - b) >= (size + s) * 1.05 + 0.2 for a, b, s in placed):
                    break
            placed.append((x, z, size))
            h = round(random.uniform(size + 0.8, max(size + 1.0, 4.0)), 1) if random.random() < 0.45 else 0.0
            self.add_object(x, z, shape=random.choice(SHAPES), size=round(size, 2), height=h)
        self.cam_yaw = random.uniform(0, 360)
        self.map.gs.clearSelection()
        self.scene_changed()

    def selected(self):
        s = [o for o in self.objs if o.isSelected()]
        return s[0] if s else None

    def selection_changed(self):
        o = self.selected()
        self.sel_box.setEnabled(o is not None)
        if o:
            self._loading = True  # the sliders update their labels, but must not edit the object
            self.sel_shape.setCurrentIndex(SHAPES.index(o.shape))
            self.sel_size.setValue(int(round(o.size_ * 100)))
            self.sel_h.setValue(int(round(o.height * 10)))
            self.sel_yaw.setValue(int(round(o.yaw)))
            self._loading = False
        for o2 in self.objs:
            o2.refresh()

    def _edit(self, **kw):
        o = self.selected()
        if not o or getattr(self, "_loading", False):
            return
        if "shape" in kw: o.shape = kw["shape"]
        if "size" in kw: o.size_ = kw["size"]
        if "height" in kw: o.height = kw["height"]
        if "yaw" in kw: o.yaw = kw["yaw"]
        o.refresh(); self.scene_changed()

    def _pick_color(self):
        o = self.selected()
        if o:
            c = QtWidgets.QColorDialog.getColor(o.color, self)
            if c.isValid():
                o.color = c; o.refresh()

    def centre(self):
        if not self.objs:
            return 0.0, 0.0
        return (sum(o.xz()[0] for o in self.objs) / len(self.objs), sum(o.xz()[1] for o in self.objs) / len(self.objs))

    def scene_changed(self):
        cx, cz = self.centre()
        a = math.radians(self.cam_yaw)
        px, pz = cx + CAM_RING * math.cos(a), cz + CAM_RING * math.sin(a)
        self.map.cam.setPos(px * PX, pz * PX)
        self.map.cam.setRotation(math.degrees(a) + 90)
        self.map.ray.setLine(px * PX, pz * PX, cx * PX, cz * PX)
        for i, s in enumerate((-1, 1)):  # 50° field of view, drawn from the icon
            b = a + math.pi + s * math.radians(25)
            self.map.fov[i].setLine(px * PX, pz * PX, (px + 9 * math.cos(b)) * PX, (pz + 9 * math.sin(b)) * PX)
        self.run_btn.setEnabled(bool(self.objs) and not self.busy)
        n = len(self.objs)
        warn = "  ·  note: the network was trained on 1–3 objects" if n > 3 else ""
        if not self.busy:
            self.statusBar().showMessage(f"{n} object(s){warn}")

    def scene_text(self) -> str:
        lines = ["# from tools/scene_viewer.py"]
        for o in self.objs:
            x, z = o.xz()
            lines.append(f"obj {o.shape} {x:.3f} {z:.3f} {o.size_:.3f} {o.color.redF():.3f} {o.color.greenF():.3f} "
                         f"{o.color.blueF():.3f} {o.height:.2f} {o.yaw:.1f}")
        lines.append(f"light {self.sunset.value() / 100:.2f} {self.sun_az.value():.0f}")
        lines.append(f"orbit {self.cam_yaw:.1f} {self.pitch.value():.0f} {self.distf.value() / 100:.2f}")
        return "\n".join(lines) + "\n"

    # ---- server
    def connect_worker(self):
        self.worker.start()
        self.worker.send({"cmd": "checkpoints"})

    def run(self):
        if not self.objs or self.busy:
            return
        self.busy = True
        self.run_btn.setEnabled(False); self.run_btn.setText("Running…")
        self.statusBar().showMessage("rendering and running the network on the server …")
        req = {"scene": self.scene_text()}
        if self.ckpt_box.currentData():
            req["ckpt"] = self.ckpt_box.currentData()
        self.worker.send(req)

    def on_reply(self, r: dict):
        if r.get("ready"):
            self.statusBar().showMessage(f"worker ready ({self.worker.where})")
            return
        if "checkpoints" in r:
            self.ckpt_box.clear()
            for i, c in enumerate(r["checkpoints"]):
                score = "" if c["dev_f_hid"] is None else f"  ·  dev hidden F {c['dev_f_hid']:.3f}"
                self.ckpt_box.addItem(f"{'★ ' if i == 0 else ''}{c['label']}{score}", c["path"])
            if not r["checkpoints"]:
                self.statusBar().showMessage("no checkpoint found: put a trained model at checkpoints/best.pt")
            return
        self.busy = False
        self.run_btn.setText("▶  Run"); self.scene_changed()
        if not r.get("ok"):
            self.statusBar().showMessage("error from server (details in the panel)")
            self.info.setText(f"<b>Error</b><pre>{r.get('error', '')[-1200:]}</pre>")
            return
        self.result = {"input": dec(r["input"], np.uint8, (256, 256, 3)), "clean": dec(r["clean"], np.uint8, (256, 256, 3)),
                       "mask": dec(r["mask_prob"], np.uint8, (256, 256)), "depth": dec(r["depth"], np.float32, (256, 256)),
                       "pts": dec(r["points"], np.float32, (r["n"], 6)), "kind": dec(r["kind"], np.int8, (r["n"],)),
                       "gt": dec(r["gt"], np.float32, (r["n_gt"], 7))}
        m = r["metrics"]
        f = lambda v: "–" if v is None or v != v else f"{v:.3f}"
        self.info.setText(
            f"<p><b>Score against the true 3D shape</b><br>hidden-point F <b>{f(m['f_hid'])}</b> · visible-point F <b>{f(m['f_vis'])}</b>"
            f"<br>full-cloud F <b>{f(m['f_all'])}</b> · Chamfer {f(m['cd_all'])}<br>mask IoU {f(m['mask_iou'])} · front-depth error {f(m['front_mae'])}</p>"
            f"<p style='color:#8a877d'>network: {'/'.join(r['ckpt'].split(' (')[0].split('/')[-2:])} ({r['ckpt'].split(' (')[-1]}<br>on {r['device']} · render {r['t_render']} s · network {r['t_model']} s</p>")
        self.statusBar().showMessage("done")
        self.show_image(); self.show_cloud(); self.reset_view()

    # ---- display
    def show_image(self):
        if not self.result:
            return
        i = self.img_mode.currentIndex()
        if i == 0: a = self.result["input"]
        elif i == 1: a = self.result["clean"]
        elif i == 2: a = np.repeat(self.result["mask"][..., None], 3, 2)
        else:
            d = self.result["depth"]; m = self.result["mask"] > 127
            lo, hi = (np.percentile(d[m], 2), np.percentile(d[m], 98)) if m.any() else (d.min(), d.max())
            t = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
            a = (np.stack([1 - t, 0.4 + 0 * t, t], -1) * 255 * m[..., None] + 230 * (~m[..., None])).astype(np.uint8)
        a = np.ascontiguousarray(a)
        q = QtGui.QImage(a.data, 256, 256, 256 * 3, QtGui.QImage.Format.Format_RGB888).copy()
        self.img.set_image(QtGui.QPixmap.fromImage(q))

    @staticmethod
    def to_view(p: np.ndarray) -> np.ndarray:
        """OpenCV camera (x right, y down, z forward) -> display (x right, y forward, z up)."""
        return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)

    def show_cloud(self):
        if not self.result:
            return
        R, s = self.result, self.psize.value()
        P = self.to_view(R["pts"][:, :3])
        if self.color_mode.currentIndex() == 0:
            c = np.clip(R["pts"][:, 3:6], 0, 1)
        else:
            c = np.array([KIND_COL[int(k)] for k in R["kind"]])
        self.pred_item.setData(pos=P, color=np.c_[c, np.ones(len(c))], size=s)
        self.pred_item.setVisible(self.show_pred.isChecked())
        G = self.to_view(R["gt"][:, :3])
        self.gt_item.setData(pos=G, color=(0.45, 0.45, 0.45, 1.0), size=max(1, s - 1))
        self.gt_item.setVisible(self.show_gt.isChecked())
        if self.color_mode.currentIndex() == 1:
            sw = lambda c: f"<span style='color:rgb({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})'>●</span>"
            self.legend.setText("  ".join(f"{sw(KIND_COL[k])} {KIND_NAME[k]}" for k in (0, 2, 3, 1)) + "  <span style='color:#737373'>●</span> ground truth")
        else:
            self.legend.setText("Drag to rotate · scroll to zoom · shift-drag to pan. Colours: the network's predicted RGB.")

    def reset_view(self, side=False):
        if not self.result:
            return
        G = self.to_view(self.result["gt"][:, :3])
        ext = np.percentile(G, 98, 0) - np.percentile(G, 2, 0)
        if side:  # orbit point: the objects' centre, seen from the right
            self.view.opts["center"] = QtGui.QVector3D(*np.median(G, 0).astype(float))
            self.view.setCameraPosition(distance=float(max(ext) * 2.2 + 2), elevation=10, azimuth=0)
        else:  # the input camera: at the origin, looking along its optical axis (+y here), same 50° field of view
            d = float(np.median(G[:, 1]))
            self.view.opts["center"] = QtGui.QVector3D(0.0, d, 0.0)
            self.view.setCameraPosition(distance=d, elevation=0, azimuth=-90)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", help="run the worker on this ssh host (user@server) instead of locally")
    ap.add_argument("--remote-dir", default="~/2d-to-3d-model",
                    help="the project folder on the ssh host (model/, simulation/, tools/scene_worker.py)")
    ap.add_argument("--remote-python", default=".venv/bin/python", help="python on the ssh host, relative to --remote-dir")
    ap.add_argument("--python", default=sys.executable, help="python with torch for the local worker")
    ap.add_argument("--project", default=str(ROOT), help="local mode: the project folder with model/, simulation/ and checkpoints/")
    ap.add_argument("--full-screen", action="store_true", help="start in full screen (F11 / Ctrl+Cmd+F toggles)")
    ap.add_argument("--snapshot", help="test mode: run one random scene, save a screenshot here, quit")
    ap.add_argument("--size", help="test mode: window size WxH instead of 50%% of the screen")
    a = ap.parse_args()
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("2D → 3D scene viewer")
    if a.host:
        remote = f"cd {a.remote_dir} && exec {a.remote_python} -u tools/scene_worker.py 2>/dev/null"
        cmd, where = ["ssh", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", a.host, remote], a.host
    else:
        cmd, where = [a.python, "-u", str(ROOT / "tools/scene_worker.py"), "--project", a.project], "this computer"
    w = MainWindow(cmd, where)
    g = app.primaryScreen().availableGeometry()  # start at 50% x 50% of the screen, centred
    w.resize(g.width() // 2, g.height() // 2)
    w.move(g.x() + g.width() // 4, g.y() + g.height() // 4)
    if a.size:
        w.resize(*map(int, a.size.split("x")))
    if a.full_screen:
        w.toggle_full_screen()
    else:
        w.show()
    if a.snapshot:
        def snap():
            img = w.grab()
            p = QtGui.QPainter(img)
            p.drawImage(w.view.mapTo(w, QtCore.QPoint(0, 0)), w.view.grabFramebuffer())
            p.end()
            img.save(a.snapshot)
            w.close()
        w.worker.reply.connect(lambda r: r.get("ready") and QtCore.QTimer.singleShot(1500, w.run))
        w.worker.reply.connect(lambda r: "metrics" in r and QtCore.QTimer.singleShot(1500, snap))
        w.worker.reply.connect(lambda r: r.get("ok") is False and QtCore.QTimer.singleShot(500, snap))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
