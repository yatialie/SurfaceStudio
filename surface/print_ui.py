"""Artist controls for physically registered print frames and filtered print inspection."""

import copy
import json
import tempfile
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from .print_layout import FONTS
from .prop_geometry import geometry
from .registered_print import bake
from .print_proof import audit


def button(label, fn):
    b = QPushButton(label)
    b.clicked.connect(lambda _checked=False: fn())
    return b


def combo(values, selected=None):
    w = QComboBox()
    for v in values:
        w.addItem(str(v))
    if selected is not None:
        w.setCurrentText(str(selected))
    return w


def number(value, lo=-10000, hi=10000):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(3)
    w.setValue(value)
    return w


def vector(field):
    values = [float(x.strip()) for x in field.text().replace("，", ",").split(",")]
    if len(values) != 3 or not np.isfinite(values).all():
        raise ValueError("方向或原点需要三个有限数值")
    return values


def vec_text(v):
    return ", ".join(str(round(float(x), 5)) for x in v)


class PrintDialog(QDialog):
    def __init__(self, studio, key):
        super().__init__(studio)
        self.mesh = copy.copy(studio.mesh)
        self.mesh.records = studio.mesh.records.copy()
        self.setWindowTitle("定位印刷")
        self.resize(1060, 760)
        self.pick = studio.last_pick or {}
        self.index = -1
        roles = self.mesh.records
        prior = roles.get(key, {}).get("value", {})
        self.recipe = copy.deepcopy(
            prior.get("printRecipe", {"resolution": 2048, "targetSize": 1024, "prints": []})
        )
        self.parts = ["*"] + [
            n
            for n, r in roles.items()
            if isinstance(r["value"], dict) and r["value"].get("kind") == "surface-region/1"
        ]
        self.edges = []
        if "face" in self.pick:
            k = self.pick["face"]
            g = geometry(self.mesh)
            self.edges = [int(e) for e in self.mesh.edge_ids[k]]
            for kind, title in (("facet", "拾取面片"), ("component", "拾取零件")):
                idx = g[kind][k]
                n = f"{title} {idx}"
                faces = np.flatnonzero(g[kind] == idx).astype("<u4")
                if n not in roles:
                    roles[n] = {
                        "source": "Viewport print selection",
                        "value": {
                            "kind": "surface-region/1",
                            "faces": faces,
                            "basis": "original-faces",
                            "ids": [],
                        },
                    }
                if n not in self.parts:
                    self.parts.append(n)
        self.sources = [""] + [
            n
            for n, r in roles.items()
            if isinstance(r["value"], dict)
            and r["value"].get("kind") == "texture-source/1"
            and "albedo" in r["value"]["maps"]
        ]
        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        root.addLayout(bar)
        self.name = QLineEdit(key if "printRecipe" in prior else "定位印刷成品")
        self.res = QSpinBox()
        self.res.setRange(128, 4096)
        self.res.setValue(self.recipe.get("resolution", 2048))
        self.mip = QSpinBox()
        self.mip.setRange(32, 4096)
        self.mip.setValue(self.recipe.get("targetSize", min(1024, self.res.value())))
        self.protect = QCheckBox("避开文字切缝")
        self.protect.setChecked(self.recipe.get("protect", True))
        for label, w in (("材质名", self.name), ("图集边长", self.res), ("验收级别", self.mip)):
            bar.addWidget(QLabel(label))
            bar.addWidget(w)
        bar.addWidget(self.protect)
        frames = QHBoxLayout()
        root.addLayout(frames)
        frames.addWidget(QLabel("印刷区域"))
        self.frames = QComboBox()
        frames.addWidget(self.frames, 1)
        for title, fn in (
            ("添加区域", self.add_frame),
            ("移除区域", self.remove_frame),
            ("载入配方", self.load_file),
            ("另存配方", self.save_file),
        ):
            frames.addWidget(button(title, fn))
        split = QSplitter()
        root.addWidget(split, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        split.addWidget(scroll)
        left = QWidget()
        scroll.setWidget(left)
        form = QFormLayout(left)
        self.frame_name = QLineEdit()
        self.part = combo(self.parts)
        self.mode = combo(["平面贴标", "圆柱环印"])
        self.up = QLineEdit()
        self.front = QLineEdit()
        self.art = combo(self.sources)
        self.fill = QLineEdit()
        for label, w in (
            ("区域名称", self.frame_name),
            ("原模型面集", self.part),
            ("印刷方式", self.mode),
            ("朝上方向 XYZ", self.up),
            ("正面朝外 XYZ", self.front),
            ("底图图源", self.art),
            ("底色（留空为透明）", self.fill),
        ):
            form.addRow(label, w)
        self.height = number(18, 0.01)
        form.addRow("印框高度 mm", self.height)
        self.flat = QGroupBox("平面对齐")
        ff = QFormLayout(self.flat)
        form.addRow(self.flat)
        self.width = number(42, 0.01)
        ff.addRow("印框宽 mm", self.width)
        self.guides = []
        for i, (label, options) in enumerate(
            (("水平", ["center", "left", "right"]), ("垂直", ["center", "top", "bottom"]))
        ):
            ref = QComboBox()
            for val, display in zip(
                options, ("面板中线", "左边" if i == 0 else "顶边", "右边" if i == 0 else "底边")
            ):
                ref.addItem(display, (val, None))
            if self.pick:
                ref.addItem("拾取表面点", ("point", self.pick))
            for edge in sorted(self.edges, key=lambda e: e != self.pick.get("edge")):
                ref.addItem(
                    ("鼠标最近的边 " if edge == self.pick.get("edge") else "拾取三角形的边 ") + str(edge),
                    ("edge", edge),
                )
            for n in self.parts[1:]:
                ref.addItem(n + " 的中线", ("region", n))
            at = combo(options)
            off = number(0)
            ff.addRow(label + "基准", ref)
            ff.addRow("对齐印框位置", at)
            ff.addRow("偏移 mm（向右／上为正）", off)
            self.guides.append((ref, at, off))
        self.cyl = QGroupBox("一圈的物理坐标")
        cf = QFormLayout(self.cyl)
        form.addRow(self.cyl)
        self.origin = QLineEdit()
        self.radius = number(50, 0.01)
        self.bottom = number(0)
        self.guards = QLineEdit()
        self.guards.setPlaceholderText("例如 20–65, 140–185")
        for title, w in (
            ("轴线原点 XYZ · mm", self.origin),
            ("半径 mm", self.radius),
            ("下沿轴向位置 mm", self.bottom),
        ):
            cf.addRow(title, w)
        cf.addRow("额外避缝区间 mm", self.guards)
        right = QWidget()
        split.addWidget(right)
        rv = QVBoxLayout(right)
        rv.addWidget(QLabel("文字在母版上的位置，以左上为原点；圆柱正面在宽度的一半。"))
        self.letters = QTableWidget(0, 8)
        self.letters.setHorizontalHeaderLabels(
            ["文字", "横向 mm", "距顶 mm", "字号 mm", "字体", "对齐", "颜色", "加粗 mm"]
        )
        rv.addWidget(self.letters)
        self.letters.setColumnWidth(0, 155)
        self.letters.horizontalHeader().setStretchLastSection(True)
        tb = QHBoxLayout()
        rv.addLayout(tb)
        tb.addWidget(button("添加文字", lambda: self.add_text({})))
        tb.addWidget(
            button(
                "移除文字",
                lambda: self.letters.removeRow(self.letters.currentRow())
                if self.letters.currentRow() >= 0
                else None,
            )
        )
        split.setSizes([385, 650])
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        go = actions.addButton("烘焙印刷", QDialogButtonBox.ButtonRole.AcceptRole)
        go.clicked.connect(self.confirm)
        actions.rejected.connect(self.reject)
        root.addWidget(actions)
        self.frames.currentIndexChanged.connect(self.select_frame)
        self.mode.currentIndexChanged.connect(self.toggle)
        if not self.recipe["prints"]:
            self.recipe["prints"].append(self.default_frame())
        self.populate(0)

    def default_frame(self):
        return {
            "name": "印刷区域 " + str(len(self.recipe["prints"]) + 1),
            "mode": "plane",
            "part": self.parts[-1] if self.pick else "*",
            "up": [0, 1, 0],
            "outward": [0, 0, 1],
            "sizeMm": [42, 18],
            "text": [{"text": "出水 R2 →", "xMm": 3, "topMm": 4, "sizeMm": 4, "color": "#FFF0CF"}],
        }

    def toggle(self, *_):
        plane = self.mode.currentIndex() == 0
        self.flat.setVisible(plane)
        self.cyl.setVisible(not plane)

    def populate(self, index):
        self.frames.blockSignals(True)
        self.frames.clear()
        self.frames.addItems([p["name"] for p in self.recipe["prints"]])
        self.frames.setCurrentIndex(index)
        self.frames.blockSignals(False)
        self.index = -1
        self.select_frame(index)

    def add_text(self, item):
        row = self.letters.rowCount()
        self.letters.insertRow(row)
        for k, (key, default) in enumerate(
            (
                ("text", "文字"),
                ("xMm", 2),
                ("topMm", 2),
                ("sizeMm", 4),
                ("font", "sans"),
                ("align", "left"),
                ("color", "#FFF0CF"),
                ("strokeMm", 0),
            )
        ):
            if key in ("font", "align"):
                self.letters.setCellWidget(
                    row,
                    k,
                    combo(
                        FONTS if key == "font" else ("left", "center", "right"), item.get(key, default)
                    ),
                )
            else:
                self.letters.setItem(row, k, QTableWidgetItem(str(item.get(key, default))))

    def select_frame(self, i):
        if i < 0:
            return
        if self.index >= 0:
            try:
                self.capture()
            except (ValueError, KeyError) as e:
                self.frames.blockSignals(True)
                self.frames.setCurrentIndex(self.index)
                self.frames.blockSignals(False)
                QMessageBox.warning(self, "参数", str(e))
                return
        self.index = i
        p = self.recipe["prints"][i]
        self.frame_name.setText(p["name"])
        self.part.setCurrentText(p["part"])
        self.mode.setCurrentIndex(int(p["mode"] == "cylinder"))
        self.toggle()
        self.up.setText(vec_text(p.get("up", [0, 1, 0])))
        self.front.setText(vec_text(p.get("front", p.get("outward", [0, 0, 1]))))
        self.art.setCurrentText(p.get("artSource", ""))
        self.fill.setText(p.get("fill", ""))
        self.width.setValue(p.get("sizeMm", [42, 18])[0])
        self.height.setValue(p.get("heightMm", p.get("sizeMm", [42, 18])[1]))
        self.origin.setText(vec_text(p.get("originMm", [0, 0, 0])))
        self.radius.setValue(p.get("radiusMm", 50))
        self.bottom.setValue(p.get("bottomMm", 0))
        self.guards.setText(", ".join(f"{a:g}–{b:g}" for a, b in p.get("protectMm", [])))
        for key, (ref, at, off) in zip(("x", "y"), self.guides):
            g = p.get("registration", {}).get(key, {})
            k = g.get("ref", "center")
            detail = g.get("id", g.get("name"))
            if k == "point":
                detail = {"face": g["face"], "weights": g["weights"]}
            ix = next(
                (
                    j
                    for j in range(ref.count())
                    if ref.itemData(j)[0] == k
                    and (
                        ref.itemData(j)[1] == detail
                        or (
                            k == "point"
                            and ref.itemData(j)[1].get("face") == detail["face"]
                            and ref.itemData(j)[1].get("weights") == detail["weights"]
                        )
                    )
                ),
                -1,
            )
            if ix < 0:
                ref.addItem("已保存基准 " + k, (k, detail))
                ix = ref.count() - 1
            ref.setCurrentIndex(ix)
            at.setCurrentText(g.get("at", k if k in ("left", "right", "top", "bottom") else "center"))
            off.setValue(g.get("offsetMm", 0))
        self.letters.setRowCount(0)
        for entry in p.get("text", []):
            self.add_text(entry)

    def capture(self):
        p = self.recipe["prints"][self.index]
        p.update(
            name=self.frame_name.text().strip(), part=self.part.currentText(), up=vector(self.up), text=[]
        )
        for key, val in (("artSource", self.art.currentText()), ("fill", self.fill.text().strip())):
            if val:
                p[key] = val
            else:
                p.pop(key, None)
        if self.mode.currentIndex() == 1:
            for key in ("outward", "sizeMm", "registration", "placement"):
                p.pop(key, None)
            p.update(
                mode="cylinder",
                front=vector(self.front),
                originMm=vector(self.origin),
                radiusMm=self.radius.value(),
                bottomMm=self.bottom.value(),
                heightMm=self.height.value(),
            )
            guards = self.guards.text().strip()
            if guards:
                p["protectMm"] = [
                    [float(x) for x in pair.strip().replace("–", "-").split("-")]
                    for pair in guards.replace("，", ",").split(",")
                ]
                if any(len(pair) != 2 for pair in p["protectMm"]):
                    raise ValueError("每个避缝区间应包含起点和终点")
            else:
                p.pop("protectMm", None)
        else:
            for key in (
                "front",
                "originMm",
                "radiusMm",
                "bottomMm",
                "heightMm",
                "radiusToleranceMm",
                "protectMm",
                "seamDegrees",
            ):
                p.pop(key, None)
            regs = {}
            for key, (ref, at, off) in zip(("x", "y"), self.guides):
                k, data = ref.currentData()
                g = {"ref": k, "at": at.currentText(), "offsetMm": off.value()}
                if k == "edge":
                    g["id"] = data
                if k == "region":
                    g["name"] = data
                if k == "point":
                    g.update(face=data["face"], weights=data["weights"])
                regs[key] = g
            # Keep a saved fractional placement if the user has not selected any registration guides.
            if (
                "placement" not in p
                or "registration" in p
                or any(g != {"ref": "center", "at": "center", "offsetMm": 0.0} for g in regs.values())
            ):
                p["registration"] = regs
            p.update(
                mode="plane", outward=vector(self.front), sizeMm=[self.width.value(), self.height.value()]
            )
        for i in range(self.letters.rowCount()):
            vals = [
                self.letters.cellWidget(i, k).currentText()
                if k in (4, 5)
                else self.letters.item(i, k).text()
                for k in range(8)
            ]
            p["text"].append(
                dict(
                    text=vals[0],
                    xMm=float(vals[1]),
                    topMm=float(vals[2]),
                    sizeMm=float(vals[3]),
                    font=vals[4],
                    align=vals[5],
                    color=vals[6],
                    strokeMm=float(vals[7]),
                )
            )
        self.frames.setItemText(self.index, p["name"])
        self.recipe.update(
            resolution=self.res.value(), targetSize=self.mip.value(), protect=self.protect.isChecked()
        )

    def add_frame(self):
        try:
            self.capture()
        except ValueError as e:
            QMessageBox.warning(self, "参数", str(e))
            return
        self.recipe["prints"].append(self.default_frame())
        self.populate(len(self.recipe["prints"]) - 1)

    def remove_frame(self):
        if len(self.recipe["prints"]) > 1:
            self.recipe["prints"].pop(self.index)
            self.populate(0)

    def load_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "载入印刷配方", "", "JSON (*.json)")
        if not path:
            return
        try:
            value = json.loads(Path(path).read_text("utf-8-sig"))
            if not value.get("prints"):
                raise ValueError("缺少印刷区域")
            self.recipe = value
            self.res.setValue(value.get("resolution", 2048))
            self.mip.setValue(value.get("targetSize", min(1024, self.res.value())))
            self.protect.setChecked(value.get("protect", True))
            self.populate(0)
        except (OSError, ValueError, TypeError, KeyError) as e:
            QMessageBox.warning(self, "配方", str(e))

    def save_file(self):
        try:
            self.capture()
            path, _ = QFileDialog.getSaveFileName(self, "保存印刷配方", "", "JSON (*.json)")
            if path:
                Path(path).write_text(json.dumps(self.recipe, ensure_ascii=False, indent=2), "utf8")
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "参数", str(e))

    def confirm(self):
        try:
            self.capture()
            self.accept()
        except (ValueError, KeyError) as e:
            QMessageBox.warning(self, "参数", str(e))


class PrintReview(QDialog):
    def __init__(self, studio, report, folder):
        super().__init__(studio)
        self.report = report
        self.folder = folder
        self.setWindowTitle("印刷远近检查")
        self.resize(820, 460)
        v = QVBoxLayout(self)
        bar = QHBoxLayout()
        v.addLayout(bar)
        self.frame = combo([f["name"] for f in report["frames"]])
        self.level = combo(report["levels"], report["targetSize"])
        bar.addWidget(self.frame)
        bar.addWidget(QLabel("贴图边长"))
        bar.addWidget(self.level)
        self.info = QLabel()
        v.addWidget(self.info)
        self.img = QLabel()
        self.img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(self.img, 1)
        self.frame.currentIndexChanged.connect(self.update_view)
        self.level.currentIndexChanged.connect(self.update_view)
        self.update_view()

    def update_view(self, *_):
        i = self.frame.currentIndex()
        n = int(self.level.currentText())
        f = self.report["frames"][i]
        v = next(z for z in f["levels"] if z["size"] == n)
        iou = "无文字" if v["textIoU"] is None else f"{v['textIoU']:.1%}"
        seam = v["wrapSeamExcessP95RGB8"]
        residual = "—" if seam is None else f"{seam:.2f}/255"
        observed = next(z for z in self.report["seamChecks"] if z["size"] == n)
        self.info.setWordWrap(True)
        self.info.setText(
            f"字形重合 {iou}　覆盖 {f['coverage']:.1%}　实测切入文字的边 {observed['edgesCrossingGlyph']}　接缝色差 P95 {residual}　整件目标级别 "
            + ("通过" if self.report["passed"] else "需调整")
        )
        self.img.setPixmap(
            QPixmap(str(Path(self.folder) / f"frame-{i + 1}-{n}.png")).scaled(
                780, 350, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        )


def open_print(studio, key, action):
    if action == "print-review":
        temp = tempfile.TemporaryDirectory(prefix="surface-print-view-")

        def show(report):
            try:
                PrintReview(studio, report, temp.name).exec()
            finally:
                temp.cleanup()

        studio.submit(
            "正在测量各级文字和接边…", lambda: audit(studio.mesh, key, preview_dir=temp.name), show
        )
        return
    dialog = PrintDialog(studio, key)
    if not dialog.exec():
        return
    name = dialog.name.text().strip()
    mesh = dialog.mesh

    def done(_):
        studio.mesh.records = mesh.records
        studio.dirty = True
        studio.agent_panel.reset()
        studio.refresh_records()
        studio.focus_material(name)
        studio.status.setText("印刷完成，可进行远近检查或保存模型")

    studio.submit("正在安排切缝、排字并烘焙…", lambda: bake(mesh, dialog.recipe, name), done)
