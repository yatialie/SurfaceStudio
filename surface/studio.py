import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QAbstractListModel, QModelIndex, QObject, Qt, QTimer, Signal
from PySide6.QtGui import (QAction, QColor, QFont, QIcon, QKeySequence, QPainter, QPainterPath,
                           QPixmap, QSyntaxHighlighter, QTextCharFormat, QSurfaceFormat)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout,
    QLabel, QListView, QListWidget, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton,
    QInputDialog, QSplitter, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from . import __version__, asset
from .agent_panel import AgentPanel
from .canvas import UVCanvas
from .export import ExportCheckError, export_model, inspect_export, source_charts
from .importers import read_fbx, read_obj
from .language import execute
from .queries import face_info
from .sections import Curve, Section
from .topology import Patch
from .viewport import Viewport, prepare_preview
from .wrap import Wrap


EXAMPLES = Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parents[1]))/"examples"
if getattr(sys,"frozen",False) and (Path(sys.executable).parent/"examples").is_dir():
    EXAMPLES = Path(sys.executable).parent/"examples"
STYLE = """
QMainWindow,QWidget{background:#171c21;color:#dbe4e9;font:10pt 'Microsoft YaHei UI';}
QFrame#bar,QFrame#bar QWidget{background:#11171b;}
QFrame#side,QFrame#side QWidget,QFrame#code,QFrame#code QWidget{background:#1d242a;}
QLabel#brand{font-size:16pt;font-weight:650;color:#eff4f5;}
QLabel#file,QLabel#dim{color:#a3b2ba;} QLabel#section{font-size:11pt;font-weight:650;color:#e9eff1;}
QLabel#stat{font-family:Consolas;font-size:17pt;font-weight:600;color:#f1f4ef;}
QLabel#chip{color:#93dbbd;} QFrame#sep{background:#354047;}
QPushButton,QToolButton,QComboBox,QFrame#bar QPushButton,QFrame#side QComboBox,QFrame#code QPushButton{
 background:#2a333b;border:1px solid #3d4952;border-radius:5px;padding:5px 10px;color:#dfebed;}
QPushButton:hover,QToolButton:hover,QComboBox:hover{border-color:#84bba9;background:#34433f;}
QPushButton:disabled,QToolButton:disabled{color:#7a8991;}
QPushButton#primary,QFrame#code QPushButton#primary{background:#a8e6c5;color:#132a21;border-color:#a8e6c5;font-weight:650;}
QToolButton::menu-indicator{width:0;} QComboBox::drop-down{border:0;width:19px;}
QListView,QListWidget,QFrame#side QListView,QFrame#side QListWidget{background:#1d242a;border:0;outline:0;}
QListView::item{padding:7px 6px;border-radius:4px;} QListView::item:selected{background:#30473f;color:#b6efd2;}
QPlainTextEdit,QFrame#code QPlainTextEdit{background:#13191e;border:1px solid #34414a;border-radius:4px;
 selection-background-color:#315347;color:#d8e3ea;font:10pt Consolas,'Microsoft YaHei UI';padding:8px;}
QSplitter::handle{background:#303b43;} QSplitter::handle:horizontal{width:1px;} QSplitter::handle:vertical{height:1px;}
QCheckBox{spacing:7px;} QCheckBox::indicator{width:13px;height:13px;}
QMenu{background:#232d33;border:1px solid #45535b;padding:4px;} QMenu::item{padding:7px 18px;}
QMenu::item:selected{background:#38564a;}
QStatusBar{background:#11171b;color:#a6b5bc;} QStatusBar::item{border:0;}
"""


def logo():
    pix = QPixmap(64,64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#a8e6c5"))
    p.drawRoundedRect(2,2,60,60,13,13)
    for pts,color in [([(12,35),(28,15),(51,23),(34,43)],"#28493b"),
                      ([(12,35),(34,43),(34,50),(12,42)],"#47745d"),
                      ([(34,43),(51,23),(51,30),(34,50)],"#142f25")]:
        path = QPainterPath()
        path.moveTo(*pts[0])
        for xy in pts[1:]: path.lineTo(*xy)
        path.closeSubpath()
        p.fillPath(path,QColor(color))
    p.end()
    return QIcon(pix)


def label(text,kind=None):
    l = QLabel(text)
    if kind: l.setObjectName(kind)
    return l


def pane(kind, margins=(16,16,16,14)):
    w = QFrame()
    w.setObjectName(kind)
    layout = QVBoxLayout(w)
    layout.setContentsMargins(*margins)
    layout.setSpacing(10)
    return w,layout


def row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(7)
    for w in widgets:
        if w is None: layout.addStretch()
        else: layout.addWidget(w)
    return layout


def button(text, fn, primary=False):
    b = QPushButton(text)
    if primary: b.setObjectName("primary")
    b.clicked.connect(lambda checked=False: fn())
    return b


class SourceColor(QSyntaxHighlighter):
    def highlightBlock(self,text):
        pattern = r'#[^\n]*|"(?:[^"\\]|\\.)*"|\b(?:surface|let|record|if|for|in|end|emit|assert|and|or|true|false)\b|\b\d+(?:\.\d+)?\b|\b\w+(?=\()'
        for m in re.finditer(pattern,text):
            s = m.group()
            color = "#78918f" if s[0]=="#" else "#e1bb82" if s[0]=='"' or s[0].isdigit() else (
                "#8fc8e3" if text[m.end():m.end()+1]=="(" else "#b2dfb9")
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color))
            self.setFormat(m.start(),len(s),fmt)


class Parts(QAbstractListModel):
    def __init__(self,counts):
        super().__init__()
        self.counts = counts

    def rowCount(self,parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.counts)+1

    def data(self,index,role):
        if role==Qt.ItemDataRole.DisplayRole:
            i = index.row()
            return "全部表面" if i==0 else f"分量 {i:02d}     {int(self.counts[i-1]):,} 面"


class Bridge(QObject):
    finished = Signal(object)


def read_model(path, unit):
    if path.suffix.lower()==".surfasset": return asset.load(path)
    if path.suffix.lower()==".obj": return read_obj(path,unit)
    if path.suffix.lower()==".fbx": return read_fbx(path)
    raise ValueError("支持 .surfasset、.obj、.fbx")


def load_workspace(path,unit):
    mesh = read_model(path,unit)
    if not len(mesh.xyz):
        raise ValueError("资产没有可显示的顶点")
    root = Patch(mesh)
    counts = np.bincount(root.parts[1],minlength=root.parts[0])
    return mesh,root,counts,prepare_preview(mesh)


def path_lines(value):
    if isinstance(value,Wrap): value = value.curve
    if isinstance(value,Section):
        lines = [path_lines(c) for c in value.curves]
        return tuple(np.concatenate(col) for col in zip(*lines)) if lines else None
    if isinstance(value,Curve) or (isinstance(value,dict) and "anchors" in value):
        seg = value.segments if isinstance(value,Curve) else value["anchors"]
        return (np.asarray([[a["xyz"],b["xyz"]] for a,b in seg]),
                np.asarray([a["face"] for a,b in seg],dtype=np.int64))
    return None


def result_text(values):
    # Build a bounded presentation without stringifying a million-face chart in the GUI thread.
    def compact(v):
        if isinstance(v,bytes):return {"PNG 字节":len(v)}
        if isinstance(v,np.ndarray):return {"条目":len(v),"示例":v[:4].tolist()}
        if isinstance(v,list) and len(v)>48:
            return {"条目":len(v),"前 4 项":[compact(x) for x in v[:4]]}
        if isinstance(v,list): return [compact(x) for x in v]
        if isinstance(v,dict): return {k:compact(x) for k,x in v.items()}
        return v
    return json.dumps(compact(values),ensure_ascii=False,indent=2)[:40000]


class Studio(QMainWindow):
    ready = Signal(str)

    def __init__(self, initial=None, agent_session=None):
        super().__init__()
        self.setWindowTitle("表面工坊 · Surface Studio")
        self.setWindowIcon(logo())
        self.resize(1430,870)
        self.setMinimumSize(1000,650)
        self.setAcceptDrops(True)
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="surface-geometry")
        self.bridge = Bridge()
        self.bridge.finished.connect(self.finish)
        self.mesh = self.domain = self.selection = self.path = self.script_path = None
        self.busy = self.dirty = False
        self.pending = None
        self.comparison_dialog = None
        self.actions_busy = []
        self.last_values = []
        self._defer_close = False
        self.make_ui()
        default = Path(initial) if initial else EXAMPLES/"Bindery-Aging-0140.surfasset"
        if not initial and not default.is_file():default=EXAMPLES/"Bindery-Layered-PBR-0130.surfasset"
        if not initial and not default.is_file():default=EXAMPLES/"pleated.surfasset"
        QTimer.singleShot(0,lambda:self.open_session(agent_session) if agent_session else self.open_path(default))

    def make_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        stack = QVBoxLayout(central)
        stack.setContentsMargins(0,0,0,0)
        stack.setSpacing(0)
        top = QFrame()
        top.setObjectName("bar")
        top.setFixedHeight(65)
        head = QHBoxLayout(top)
        head.setContentsMargins(19,7,20,7)
        icon = QLabel()
        icon.setPixmap(self.windowIcon().pixmap(32,32))
        self.filename = label("","file")
        for w in (icon,label("表面工坊","brand"),self.filename): head.addWidget(w)
        head.addStretch()
        self.work_mode=QComboBox()
        self.work_mode.addItems(["几何编辑","Agent 模式"])
        head.addWidget(self.work_mode)
        self.samples = QToolButton()
        self.samples.setText("示例 ▾")
        self.samples.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        for title,file in (("修书工作桌 · 独立旧化贴图","Bindery-Aging-0140.surfasset"),
                           ("装帧工作室 · 分层木材 PBR","Bindery-Layered-PBR-0130.surfasset"),
                           ("装帧工作室 · 三级贴图精度","Bindery-Precision-0120.surfasset"),
                           ("教室墙体 · 实物尺寸材质样本","Wall-Finishes-0110.surfasset"),("教室墙体 · 待铺材质","Wall-blank-0110.surfasset"),
                           ("潮汐水瓶 · 连续印刷与文字","Bottle-Printed-090.surfasset"),("水瓶 · 匿名白模","Bottle-blank-090.surfasset"),
                           ("咖啡机 · 擦拭后的干燥杯印","Espresso-Wiped-070.surfasset"),
                           ("咖啡机 · 写实污渍与磨损图层","Espresso-Used-060.surfasset"),
                           ("咖啡机 · 干净工业材质与丝印","Espresso-PBR-050.surfasset"),("咖啡机 · 匿名白模","Espresso-blank-050.surfasset"),
                           ("抽屉柜 · 内在图集与可动零件","Cabinet-PBR-040.surfasset"),("抽屉柜 · 匿名白模","Cabinet-blank-040.surfasset"),
                           ("书桌 · 已绘制 PBR","Desk-PBR-030.surfasset"),("书桌 · 匿名白模","Desk-blank-030.surfasset")):
            if (EXAMPLES/file).is_file():menu.addAction(title,lambda checked=False,f=file:self.open_path(EXAMPLES/f))
        menu.addAction("褶袖 · 环绕与母版 UV",lambda:self.open_path(EXAMPLES/"pleated.surfasset"))
        menu.addAction("三层袖筒 · 接缝验收",lambda:self.open_path(EXAMPLES/"sleeves.surfasset"))
        if (EXAMPLES/"Mage-Silver-Dragon.surfasset").exists():
            menu.addAction("Agent 练习 · 法师白模",lambda:self.open_path(EXAMPLES/"Mage-blank.surfasset"))
        for title,file in [("Agent 自动复测 · 法师","Agent-Mage-021.surfasset"),
                           ("Agent 自动复测 · Seed-san","Agent-Seed-san-021.surfasset")]:
            if (EXAMPLES/file).is_file():
                menu.addAction(title,lambda checked=False,f=file:self.open_path(EXAMPLES/f))
        self.samples.setMenu(menu)
        self.open_btn = button("打开模型",self.open_dialog)
        self.save_btn = button("保存资产",self.save_dialog)
        self.export_btn = QToolButton()
        self.export_btn.setText("导出模型 ▾")
        self.export_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        export_menu=QMenu(self.export_btn)
        export_menu.addAction("检查当前 GLB",self.check_current_export)
        export_menu.addAction("导出模型…",self.export_dialog)
        self.export_btn.setMenu(export_menu)
        self.compare_btn=button("参考对比",self.open_comparison)
        self.sample_btn=button("材质样本",self.material_samples)
        self.material_btn=button("材质工作台",self.material_workbench)
        for w in (self.samples,self.open_btn,self.save_btn,self.material_btn,self.sample_btn,self.compare_btn,self.export_btn): head.addWidget(w)
        stack.addWidget(top)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        stack.addWidget(split,1)
        left,side = pane("side")
        left.setMinimumWidth(175)
        side.addWidget(label("模型数据","section"))
        self.vertices = label("—","stat")
        self.triangles = label("—","stat")
        side.addWidget(label("顶点","dim")); side.addWidget(self.vertices)
        side.addWidget(label("三角面","dim")); side.addWidget(self.triangles)
        self.units = label("","chip")
        side.addWidget(self.units)
        self.precision_btn=button("尺寸与精度",self.physical_precision)
        side.addWidget(self.precision_btn)
        self.overlay_btn=button("贴图叠加与烘焙",self.bitmap_overlays);side.addWidget(self.overlay_btn)
        side.addSpacing(12)
        side.addWidget(label("表面分量","section"))
        self.parts = QListView()
        side.addWidget(self.parts,3)
        side.addWidget(label("查询记录","section"))
        self.records = QListWidget()
        self.records.currentTextChanged.connect(self.show_record)
        self.records.itemDoubleClicked.connect(lambda item:self.focus_material(item.text()))
        self.records.setToolTip("双击材质记录，在三维视图中定位纹样")
        side.addWidget(self.records,2)
        split.addWidget(left)
        middle,mid = pane("middle",(0,0,0,0))
        mid.setSpacing(0)
        strip = QFrame()
        vh = QHBoxLayout(strip)
        vh.setContentsMargins(12,7,12,7)
        self.mode = QComboBox()
        self.mode.addItems(["三维视图","母版 UV"])
        self.mode.currentIndexChanged.connect(self.switch_view)
        self.up = QComboBox()
        self.up.addItems(["Y 向上","Z 向上"])
        self.up.currentIndexChanged.connect(self.set_up)
        self.wire = QCheckBox("线框")
        self.wire.toggled.connect(self.set_wire)
        self.paths = QCheckBox("路径")
        self.paths.setChecked(True)
        self.paths.toggled.connect(self.set_paths)
        self.reset_btn = button("复位",lambda:self.viewport.frame_selection())
        self.camera_btn=QToolButton()
        self.camera_btn.setText("检查机位 ▾")
        self.camera_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.camera_menu=QMenu(self.camera_btn)
        self.camera_btn.setMenu(self.camera_menu)
        self.camera_btn.hide()
        self.pbr_btn=QToolButton()
        self.pbr_btn.setText("PBR ▾");self.pbr_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.pbr_menu=QMenu(self.pbr_btn);self.pbr_btn.setMenu(self.pbr_menu)
        for title,light in (("中性棚光","neutral"),("固定侧光","side"),("暖冷棚光","studio")):
            self.pbr_menu.addAction(title,lambda checked=False,k=light:self.inspect_pbr(k,0))
        self.pbr_menu.addSeparator()
        for i,title in enumerate(("底色","切线法线","基底粗糙度","清漆强度","清漆粗糙度"),1):
            self.pbr_menu.addAction(title,lambda checked=False,k=i:self.inspect_pbr(None,k))
        for w in (self.mode,self.up): vh.addWidget(w)
        vh.addStretch()
        for w in (self.wire,self.paths,self.pbr_btn,self.camera_btn,self.reset_btn): vh.addWidget(w)
        mid.addWidget(strip)
        self.views = QStackedWidget()
        self.viewport = Viewport()
        self.canvas = UVCanvas()
        self.views.addWidget(self.viewport); self.views.addWidget(self.canvas)
        self.viewport.picked.connect(self.show_face)
        self.canvas.sampled.connect(self.show_anchor)
        self.canvas.missed.connect(lambda:self.status.setText("当前位置是 UV 岛之间的留白"))
        mid.addWidget(self.views,1)
        self.gesture = label("左键旋转或点选面　·　右键平移　·　滚轮缩放","dim")
        self.gesture.setContentsMargins(13,7,9,7)
        mid.addWidget(self.gesture)
        split.addWidget(middle)
        right,code = pane("code",(13,13,13,12))
        right.setMinimumWidth(265)
        self.presets = QToolButton()
        self.presets.setText("查询模板 ▾")
        self.presets.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        qm = QMenu(self)
        for title,kind in (("整件道具自动展 UV","atlas"),("道具零件测量","assembly"),("选区拓扑","topology"),("中部截面","section"),("环绕与母版 UV","wrap")):
            qm.addAction(title,lambda checked=False,k=kind:self.preset(k))
        qm.addSeparator()
        qm.addAction("打开 .surf 程序…",self.load_script)
        qm.addAction("保存当前程序…",self.save_script)
        self.presets.setMenu(qm)
        code.addLayout(row(label("几何程序","section"),None,self.presets))
        vertical = QSplitter(Qt.Orientation.Vertical)
        self.editor = QPlainTextEdit()
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.coloring = SourceColor(self.editor.document())
        vertical.addWidget(self.editor)
        result_box,res = pane("code",(0,6,0,0))
        self.run_btn = button("▶  运行",self.run_program,True)
        self.time = label("Ctrl + Enter","dim")
        res.addLayout(row(self.run_btn,None,self.time))
        res.addWidget(label("结果","section"))
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        res.addWidget(self.output,1)
        vertical.addWidget(result_box)
        vertical.setSizes([440,250])
        code.addWidget(vertical,1)
        self.work_panels=QStackedWidget()
        self.agent_panel=AgentPanel(self)
        self.work_panels.addWidget(right);self.work_panels.addWidget(self.agent_panel)
        self.work_mode.currentIndexChanged.connect(self.work_panels.setCurrentIndex)
        split.addWidget(self.work_panels)
        split.setSizes([215,820,365])
        split.setStretchFactor(1,1)
        self.status = label("正在准备工作台","dim")
        self.gpu = label("","dim")
        self.statusBar().addWidget(self.status,1); self.statusBar().addPermanentWidget(self.gpu)
        self.viewport.backend.connect(lambda text:self.gpu.setText(text.split("/")[0][:40]))
        self.actions_busy = [self.samples,self.open_btn,self.save_btn,self.material_btn,self.sample_btn,self.precision_btn,self.overlay_btn,self.compare_btn,self.export_btn,
                             self.run_btn,self.presets,self.parts]
        for key,fn in [("Ctrl+O",self.open_dialog),("Ctrl+S",self.save_dialog),("Ctrl+Return",self.run_program),
                       ("Ctrl+Enter",self.run_program)]:
            action = QAction(self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(fn)
            self.addAction(action)

    def submit(self, message, fn, done):
        if self.busy: return
        self.busy = True
        self.pending = done
        self.status.setText(message)
        for action in self.actions_busy: action.setEnabled(False)
        begin = time.perf_counter()
        future = self.pool.submit(fn)
        def complete(f):
            try: data,err = f.result(),None
            except Exception as exc: data,err = None,str(exc) or type(exc).__name__
            self.bridge.finished.emit((data,err,time.perf_counter()-begin))
        future.add_done_callback(complete)

    def finish(self,payload):
        data,err,secs = payload
        callback,self.pending = self.pending,None
        self.busy = False
        for w in self.actions_busy: w.setEnabled(True)
        self.time.setText(f"{secs*1000:,.0f} ms")
        if err:
            self.status.setText("操作未完成")
            self.output.setPlainText(err)
            self.ready.emit("error")
        else:
            try:
                callback(data)
                self.ready.emit("ok")
            except Exception as exc:
                self.output.setPlainText(str(exc))
                self.status.setText("显示结果时出错")
                self.ready.emit("error")
        if self._defer_close:
            self._defer_close = False
            self.close()

    def may_discard(self):
        if self.dirty or self.editor.document().isModified():
            choice = QMessageBox.question(self,"未保存的修改","模型记录或程序有未保存的修改。放弃修改并继续？",
                                          QMessageBox.StandardButton.Discard|QMessageBox.StandardButton.Cancel,
                                          QMessageBox.StandardButton.Cancel)
            return choice == QMessageBox.StandardButton.Discard
        return True

    def open_dialog(self):
        if self.busy: return
        path,_ = QFileDialog.getOpenFileName(self,"打开三维模型","","三维模型 (*.surfasset *.obj *.fbx)")
        if path: self.open_path(Path(path))

    def open_session(self,folder):
        from .agent import Session
        s=Session(folder)
        self.open_path(s.snapshot(s.header()["revision"]),session=s)

    def open_path(self,path,session=None):
        if self.busy or not self.may_discard(): return
        path = Path(path)
        unit = "source"
        if path.suffix.lower()==".obj":
            choices = ["保留源数值","毫米 (mm)","厘米 (cm)","米 (m)"]
            chosen,ok = QInputDialog.getItem(self,"OBJ 坐标单位","此 OBJ 使用的长度单位",choices,0,False)
            if not ok: return
            unit = ["source","mm","cm","m"][choices.index(chosen)]
        known = path.resolve().parent == EXAMPLES.resolve()
        def done(payload):
            self.mesh,self.domain,counts,preview = payload
            self.last_pick=None
            self.agent_panel.reset()
            self.path,self.selection,self.dirty = path,self.domain,False
            self.vertices.setText(f"{len(self.mesh.xyz):,}"); self.triangles.setText(f"{len(self.mesh.triangles):,}")
            self.units.setText(f'{self.mesh.meta["unit"]}  ·  {len(counts):,} 个分量')
            self.filename.setText("   /   "+path.name)
            self.parts_model = Parts(counts)
            self.parts.setModel(self.parts_model)
            self.parts.selectionModel().currentChanged.connect(lambda cur,old:self.select_part(cur))
            self.parts.setCurrentIndex(self.parts_model.index(0,0))
            z_up = (known and path.stem=="sleeves") or self.mesh.meta.get("source_axes",["",""])[1].endswith("Z")
            self.up.setCurrentIndex(int(z_up))
            self.viewport.display(preview,z_up,self.mesh.meta.get("previewCamera"))
            self.camera_menu.clear()
            cameras=self.mesh.meta.get("inspectionCameras",{})
            self.camera_btn.setVisible(bool(cameras))
            if cameras:
                for title,camera in {"全景":self.mesh.meta.get("previewCamera"),**cameras}.items():
                    self.camera_menu.addAction(title,lambda checked=False,c=camera:self.inspect_camera(c))
            self.mode.setCurrentIndex(0)
            sample = path.with_suffix(".surf")
            self.script_path = sample if known and sample.exists() else None
            if self.script_path:
                self.editor.setPlainText(sample.read_text(encoding="utf-8"))
            else: self.editor.setPlainText("surface 1\nemit overview(selection)\nemit topology(selection)\n")
            self.editor.document().setModified(False)
            self.output.setPlainText(result_text(self.domain.summary()))
            self.refresh_records()
            if known and path.name=="Desk-blank-030.surfasset":
                self.work_mode.setCurrentIndex(1)
                self.agent_panel.prompt.setPlainText("识别桌板、抽屉和各把手。给书桌制作胡桃木与黄铜 PBR，让 8 毫米金色花纹从右侧桌面跨过前倒角，自行展 UV 并导出完整 GLB。")
            if known and path.name=="Cabinet-blank-040.surfasset":
                self.work_mode.setCurrentIndex(1)
                self.agent_panel.prompt.setPlainText("识别柜面、抽屉前板和把手。制作胡桃木与黄铜材质，在柜面右侧画宽 8 毫米的金纹，顶面延伸 120 毫米，沿前沿到前立面下行 8 毫米。核对拼接边和 1024 级别细线。导出各抽屉可单独选取、把手随动的 GLB。")
            if known and path.name=="Espresso-blank-050.surfasset":
                self.work_mode.setCurrentIndex(1)
                self.agent_panel.prompt.setPlainText("从匿名几何识别咖啡机机壳、两套粉碗和手柄、接水盘及四个脚垫。制作青色烤漆、拉丝钢、深色塑料和橡胶。在右侧外板印 42 × 24 毫米的原创双色杯子标记，检查 1024 级可读性，导出带零件层级的 4K PBR GLB。")
            if known and path.name=="Mage-blank.surfasset":
                self.work_mode.setCurrentIndex(1)
                brush=EXAMPLES/"brushes"/"silver-dragon.png"
                if brush.exists():self.agent_panel.pending_art.append(str(brush))
                self.agent_panel.prompt.setPlainText("从白模识别角色自身的左肩和上臂，记录依据和不确定性。用所附银龙素材沿上臂绕一圈到肘上方，核对整幅纹样并导出完整 GLB。")
            if session is not None:
                self.work_mode.setCurrentIndex(1);self.agent_panel.attach(session)
            self.status.setText("已载入模型")
        self.submit("正在读取几何并建立索引…",lambda:load_workspace(path,unit),done)

    def select_part(self,index):
        if self.domain is None or self.busy: return
        i = index.row()
        self.selection = self.domain if i==0 else self.domain.component(i-1)
        self.viewport.select(None if i==0 else self.selection.faces)
        self.status.setText(f"选区包含 {len(self.selection.faces):,} 个三角面")

    def inspect_camera(self,camera):
        self.parts.setCurrentIndex(self.parts_model.index(0,0))
        self.viewport.select(None)
        self.mode.setCurrentIndex(0)
        self.viewport.look_from(camera)

    def inspect_pbr(self,lighting,channel):
        self.mode.setCurrentIndex(0)
        if lighting:self.viewport.pbr_lighting=lighting
        self.viewport.pbr_channel=channel
        self.viewport.update()

    def refresh_records(self):
        self.records.blockSignals(True)
        self.records.clear()
        self.records.addItems(list(self.mesh.records))
        self.records.blockSignals(False)
        charts = source_charts(self.mesh)
        self.chart_name = charts[0] if charts else None
        self.paint_name=None
        for key,r in reversed(list(self.mesh.records.items())):
            if asset.is_paint(r["value"]) and r["value"]["chart"] in charts:
                self.paint_name=key;self.chart_name=r["value"]["chart"];break
        for key,r in reversed(list(self.mesh.records.items())):
            v=r["value"]
            if isinstance(v,dict) and (v.get("application")=="weathered" or "timberRecipe" in v or "printRecipe" in v or "sampleRecipe" in v) and v.get("chart") in charts:
                self.paint_name=key;self.chart_name=v["chart"];break
        preferred=self.mesh.meta.get("previewPaint")
        chosen=self.mesh.records.get(preferred,{}).get("value",{})
        if asset.is_paint(chosen) and chosen["chart"] in charts:
            self.paint_name,self.chart_name=preferred,chosen["chart"]
        self.display_material()
        for r in self.mesh.records.values():
            line = path_lines(r["value"])
            if line is not None:
                self.viewport.set_paths(*line)
                break

    def display_material(self):
        chart=self.mesh.records[self.chart_name]["value"] if self.chart_name else None
        paint=self.mesh.records[self.paint_name]["value"] if self.paint_name else None
        if paint and (paint["chart"]!=self.chart_name or asset.chart_digest(chart)!=paint["chartDigest"]):
            paint=None;self.paint_name=None
        self.canvas.set_chart(self.mesh,chart,paint)
        self.viewport.set_paint(self.mesh,chart,paint)

    def show_record(self,name):
        if self.mesh is None or name not in self.mesh.records: return
        v = self.mesh.records[name]["value"]
        if asset.is_paint(v):
            self.paint_name=name;self.chart_name=v["chart"];self.display_material()
            self.mode.setCurrentIndex(0)
            self.output.setPlainText(result_text({k:t for k,t in v.items() if not isinstance(t,bytes)}))
        elif asset.is_chart(v):
            self.chart_name = name
            self.paint_name=next((k for k,r in reversed(list(self.mesh.records.items()))
                                  if asset.is_paint(r["value"]) and r["value"]["chart"]==name),None)
            self.display_material()
            self.mode.setCurrentIndex(1)
            self.output.setPlainText(f"{name}\n{len(v['faces']):,} 个参数三角形\n点击 UV 可回查原模型。")
        elif isinstance(v,dict) and v.get("kind")=="surface-region/1":
            self.viewport.select(v["faces"])
            self.output.setPlainText(result_text(v))
        else:
            line = path_lines(v)
            if line is not None:
                self.mode.setCurrentIndex(0)
                self.viewport.set_paths(*line)
                self.output.setPlainText(result_text({k:x for k,x in v.items() if k!="anchors"}))
            else: self.output.setPlainText(result_text(v))

    def show_face(self,id_):
        if self.domain:
            self.viewport.mark_face(id_)
            info=face_info(self.domain,id_)
            self.last_pick={"face":id_,"weights":[1/3]*3,"xyz":np.mean(info["xyz"],axis=0).tolist(),
                            "location":"picked_face_center"}
            precise=getattr(self.viewport,"pick_address",None);self.viewport.pick_address=None
            if precise is not None and precise[0]==id_:
                _,weights,side=precise
                self.last_pick.update(weights=weights.tolist(),xyz=(weights@np.asarray(info["xyz"])).tolist(),
                                      edge=int(self.mesh.edge_ids[id_,side]),location="picked_surface")
            self.output.setPlainText(result_text({**info,"pickedSurface":self.last_pick}))
            edge=self.last_pick.get("edge")
            self.status.setText(f"已选中原始面 {id_}"+(f" · 最近的基准边 {edge}" if edge is not None else ""))

    def focus_material(self,name):
        if self.mesh is None or name not in self.mesh.records:return
        paint=self.mesh.records[name]["value"]
        if not asset.is_paint(paint):return
        self.show_record(name)
        chart=self.mesh.records[paint["chart"]]["value"]
        ids=np.asarray(chart["faces"],dtype=int)
        components=np.unique(self.domain.parts[1][ids])
        if len(components)==1:self.parts.setCurrentIndex(self.parts_model.index(int(components[0])+1,0))
        data=self.viewport.data
        bounds=data.vertices[self.mesh.triangles[ids],:3].reshape(-1,3)
        lo,hi=bounds.min(axis=0),bounds.max(axis=0)
        center=(lo+hi)/2
        self.viewport.target=np.array([center[0],center[2],-center[1]]) if self.viewport.z_up else center
        self.viewport.distance=max(.18,float(np.linalg.norm(hi-lo))*1.65)
        if paint["kind"] in ("prop-paint/1","prop-paint/2"):
            self.viewport.update()
            return
        intent=self.mesh.records[paint["winding"]+"_intent"]["value"]
        frame=intent["report"]["phaseFrame"]
        route=self.mesh.records[paint["winding"]+"_path"]["value"]["anchors"]
        a=np.array([p["xyz"] for p,q in route]);b=np.array([q["xyz"] for p,q in route])
        distances=np.r_[0,np.cumsum(np.linalg.norm(b-a,axis=1))]
        j=min(len(a)-1,np.searchsorted(distances[1:],distances[-1]*.14))
        from .agent_geometry import station_values
        h=station_values(a[j:j+1],intent["axis"],intent.get("guide"))[0]
        axis_center=np.array([np.interp(h,frame["stations"],v) for v in np.array(frame["centers"]).T])
        ray=a[j]-axis_center
        if self.viewport.z_up:ray=ray[[0,2,1]]*[1,1,-1]
        if np.linalg.norm(ray)>0:
            ray=ray/np.linalg.norm(ray)
            self.viewport.yaw=float(np.arctan2(ray[0],ray[2]))
            self.viewport.pitch=float(np.arcsin(np.clip(ray[1],-.992,.992)))
        self.viewport.update()
        self.status.setText("已定位纹样 · 选择全部表面并复位可查看整模")

    def show_anchor(self,pt):
        self.viewport.mark_face(pt["face"])
        self.last_pick=pt
        self.output.setPlainText(result_text(pt))
        self.status.setText(f"母版 UV 对应原始面 {pt['face']}")

    def switch_view(self,i):
        self.views.setCurrentIndex(i)
        self.gesture.setText("点击画布，读取对应三角面、重心权重和三维坐标" if i else
                             "左键旋转或点选面　·　右键平移　·　滚轮缩放")

    def set_up(self,i):
        self.viewport.z_up = bool(i)
        self.viewport.update()

    def set_wire(self,value):
        self.viewport.wire=value; self.viewport.update()

    def set_paths(self,value):
        self.viewport.show_curves=value; self.viewport.update()

    def preset(self,kind):
        axis = "[0,0,1]" if self.viewport.z_up else "[0,1,0]"
        code = {"atlas":"record objectUV = texel_atlas(model, 2048, 6)\nemit objectUV",
                "assembly":'emit geometry_page(model, "component", 0, 40)',
                "topology":"emit topology(selection)",
                "section":f"let axis = {axis}\nlet s = extent(selection, axis)\n"
                          "emit section(selection, axis, (s[0] + s[1]) / 2)",
                "wrap":f"let w = auto_spiral(selection, {axis}, [1,0,0], 1)\nemit w\n"
                       'if w.status == "ok"\n    record path = route(w)\n    record localUV = chart(w)\nend'}[kind]
        if self.editor.document().isModified() and not self.confirm_script(): return
        self.editor.setPlainText(("surface 4\n" if kind in ("assembly","atlas") else "surface 1\n")+code+"\n")
        self.script_path = None
        self.editor.document().setModified(False)

    def confirm_script(self):
        return QMessageBox.question(self,"替换程序","当前程序有未保存的编辑，替换它？")==QMessageBox.StandardButton.Yes

    def load_script(self):
        if self.editor.document().isModified() and not self.confirm_script(): return
        path,_ = QFileDialog.getOpenFileName(self,"打开程序","","表面程序 (*.surf)")
        if path:
            self.script_path = Path(path)
            self.editor.setPlainText(self.script_path.read_text(encoding="utf-8-sig"))
            self.editor.document().setModified(False)

    def save_script(self):
        path,_ = QFileDialog.getSaveFileName(self,"保存程序","query.surf","表面程序 (*.surf)")
        if path:
            self.script_path=Path(path)
            self.script_path.write_text(self.editor.toPlainText(),encoding="utf-8")
            self.editor.document().setModified(False)

    def run_program(self):
        if self.mesh is None or self.busy: return
        if self.work_mode.currentIndex()==1:
            self.agent_panel.start();return
        source = self.editor.toPlainText()
        mesh,root,selected = self.mesh,self.domain,self.selection
        def work():
            lines = []
            def collect(value):
                line = path_lines(value)
                if line is not None: lines.append(line)
            before = mesh.records
            _,outputs = execute(source,mesh,domain=root,selection=selected,observer=collect)
            changed = any(before.get(k) is not v for k,v in mesh.records.items())
            return result_text(outputs),lines,changed
        def done(data):
            txt,lines,changed = data
            self.output.setPlainText(txt)
            self.dirty |= changed
            if changed:
                self.agent_panel.reset()
                self.refresh_records()
            if lines: self.viewport.set_paths(*(np.concatenate(col) for col in zip(*lines)))
            self.status.setText("程序执行完成")
        self.submit("正在执行几何程序…",work,done)

    def save_dialog(self):
        if self.mesh is None or self.busy: return
        path,_ = QFileDialog.getSaveFileName(self,"保存表面资产",self.path.stem+"-work.surfasset","表面资产 (*.surfasset)")
        if path: self.save_path(Path(path))

    def save_path(self,path):
        def done(_):
            self.path,self.dirty = path,False
            self.filename.setText("   /   "+path.name)
            self.status.setText("已保存资产与查询记录")
        self.submit("正在保存资产…",lambda:asset.save(self.mesh,path),done)

    def export_dialog(self):
        if self.mesh is None or self.busy: return
        fmt = "glTF 二进制 (*.glb);;Wavefront OBJ (*.obj)"
        path,_ = QFileDialog.getSaveFileName(self,"导出完整模型（应用当前母版 UV）",self.path.stem+".glb",fmt)
        if path: self.export_path(Path(path))

    def open_comparison(self):
        if self.mesh is None or self.busy:return
        from .comparison_ui import ComparisonDialog
        if self.comparison_dialog is None:
            self.comparison_dialog=ComparisonDialog(self)
        self.comparison_dialog.reload_choices()
        self.comparison_dialog.show()
        self.comparison_dialog.raise_()
        self.comparison_dialog.activateWindow()

    def material_samples(self):
        if self.mesh is None or self.busy:return
        from .sample_ui import SampleDialog
        dialog=SampleDialog(self)
        dialog.exec()

    def physical_precision(self):
        if self.mesh is None or self.busy:return
        from .precision_ui import PrecisionDialog
        dialog=PrecisionDialog(self)
        dialog.exec()
        if dialog.next_path:
            self.open_path(dialog.next_path)

    def bitmap_overlays(self):
        if self.mesh is None or self.busy:return
        from .overlay_ui import OverlayDialog
        OverlayDialog(self).exec()

    def check_current_export(self):
        if self.mesh is None or self.busy:return
        from dataclasses import replace
        mesh=replace(self.mesh,records=self.mesh.records.copy())
        chart,paint=self.chart_name,self.paint_name
        self.submit("正在检查当前 GLB…",lambda:inspect_export(mesh,"glb",chart,paint_name=paint),self.show_export_check)

    def show_export_check(self,report,file=None):
        if not report["passed"]:
            status,text="导出检查发现错误","请根据下方报告修复后重新导出。"
        elif report["warnings"]:
            status,text="导出检查完成，有提示","可导出。下方列出自动修复和需要确认的项目。"
        else:
            status,text="导出检查通过","几何、贴图与受光数据已检查。"
        if file:status="已导出 "+Path(file).name+(" · 有提示" if report["warnings"] else "")
        titles={"geometry-only":"当前为无材质导出","texture-missing":"缺少贴图","texture-invalid":"贴图打不开或格式不符",
                "texture-size":"贴图分辨率不一致","geometry-degenerate":"发现零面积三角面",
                "position-overflow":"模型超出文件数值范围","uv-missing":"着色面缺少 UV","uv-degenerate":"着色面的 UV 塌陷",
                "uv-outside":"部分 UV 超出图集","material-partial":"部分面未使用当前材质",
                "normals-generated":"已准备补齐缺失法线","tangent-frame":"受光方向有误"}
        lines=[text,f"三角面 {report['triangles']:,}　错误 {report['errors']}　提示 {report['warnings']}"]
        if report.get("lightingData",{}).get("tangents"):
            lines.append("带材质 GLB 包含几何法线和 MikkTSpace 切线。")
        for item in report["issues"]:
            prefix="错误" if item["severity"]=="error" else "提示"
            lines.append(f"{prefix} · {titles.get(item['code'],item['message'])}")
        self.output.setPlainText("\n".join(lines)+"\n\n"+result_text(report))
        self.status.setText(status)

    def material_workbench(self):
        if self.mesh is None or self.busy:return
        from .material_workbench import MaterialWorkbench
        from .weathering import bake_stack,layer,layer_args
        d=MaterialWorkbench(self)
        if not d.exec():return
        key=d.paints.currentText();mesh=self.mesh
        if d.action in ("print","print-review"):
            from .print_ui import open_print
            open_print(self,key,d.action);return
        if d.action in ("timber","seams"):
            from .timber_ui import open_timber
            open_timber(self,key,d.action,max(0,d.wood_list.currentRow()+1) if d.wood_list.isVisibleTo(d) else 0)
            return
        if d.action=="agent":
            self.work_mode.setCurrentIndex(1);self.agent_panel.prompt.setPlainText(d.brief.toPlainText());self.agent_panel.start();return
        if d.action=="export":
            from .texture_set import export_set
            path,_=QFileDialog.getSaveFileName(self,"导出完整 PBR 贴图包",key+".zip","PBR 贴图包 (*.zip)")
            if path:self.submit("正在导出材质通道与遮罩…",lambda:export_set(mesh,key,path),lambda r:self.status.setText("已导出 "+r["file"]))
            return
        if d.action=="import":
            from .texture_source import CHANNELS,build_source,import_image
            file,_=QFileDialog.getOpenFileName(self,"导入材质图源","","图像 (*.png *.jpg *.jpeg *.tif *.tiff *.webp)")
            if not file:return
            name,ok=QInputDialog.getText(self,"图源","记录名称",text=Path(file).stem)
            if not ok or not name.strip():return
            if name in mesh.records:
                self.status.setText("该记录名已存在，请选择新的图源名称");return
            role,ok=QInputDialog.getItem(self,"图源用途","通道",sorted(CHANNELS),0,False)
            if not ok:return
            width,ok=QInputDialog.getDouble(self,"物理尺度","整张纹理宽度（毫米）",100,.01,10000,2)
            if not ok:return
            def work():
                value=build_source({role:import_image(file)},width,{"origin":"desktop import","description":Path(file).name})
                return {**mesh.records,name:{"source":"desktop import","value":value}}
        else:
            changes=d.edited_layers();p=mesh.records[key]["value"];settings=p["aoSettings"];drafts=dict(d.drafts)
            def work():
                table=mesh.records.copy()
                for n,opacity,enabled in changes:
                    spec=drafts[n] if n in drafts else table[n]["value"]
                    options=layer_args(spec);options.update(opacity=opacity,enabled=enabled)
                    table[n]={"source":"desktop layer edit","value":layer(**options)}
                order=[x[0] for x in changes]
                value=bake_stack(mesh,table,p["basePaint"],order,settings["radiusMm"],settings["spacingMm"],settings["directions"])
                table[key]={"source":"desktop stack edit","value":value};return table
        def done(table):
            mesh.records=table;self.dirty=True;self.agent_panel.reset();self.refresh_records()
            self.status.setText("材质工程已更新，可保存资产")
        self.submit("正在更新材质工程…",work,done)

    def export_path(self,path):
        from dataclasses import replace
        mesh,name = replace(self.mesh,records=self.mesh.records.copy()),self.chart_name
        paint=self.paint_name if path.suffix.lower()==".glb" else None
        def done(info):
            self.show_export_check(info["preflight"],info.get("file"))
        def work():
            try:return export_model(mesh,path,name,paint_name=paint)
            except ExportCheckError as exc:return {"preflight":exc.report}
        self.submit("正在检查并导出模型…",work,done)

    def dragEnterEvent(self,event):
        if event.mimeData().hasUrls() and not self.busy: event.acceptProposedAction()

    def dropEvent(self,event):
        path = Path(event.mimeData().urls()[0].toLocalFile())
        if path.suffix.lower() in (".surfasset",".fbx",".obj"): self.open_path(path)

    def closeEvent(self,event):
        if self.busy:
            self._defer_close=True
            self.agent_panel.interrupt()
            event.ignore()
        elif not self.may_discard(): event.ignore()
        else:
            self.pool.shutdown(wait=False)
            event.accept()


def configure():
    fmt = QSurfaceFormat()
    fmt.setVersion(3,3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(0)
    QSurfaceFormat.setDefaultFormat(fmt)


def main():
    configure()
    app = QApplication(sys.argv)
    app.setApplicationName("Surface Studio")
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    if len(sys.argv)>2 and sys.argv[1]=="--agent-session":
        window=Studio(agent_session=sys.argv[2])
    else:
        window=Studio(sys.argv[1] if len(sys.argv)>1 else None)
    window.show()
    return app.exec()
