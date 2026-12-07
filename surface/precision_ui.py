"""Dimension calibration and tiered texel density in the desktop workbench."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QFileDialog, QFormLayout,
    QHeaderView, QLabel, QLineEdit, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget)

from . import asset
from .model import require
from .precision import ATLAS_SIZES, MM, calibrated, dimensions, measure, policy, propose
from .sample_ui import button, combo, number, row


TITLES = ("一级 · 近看细件", "二级 · 交互道具", "三级 · 建筑表面")


def integer(lo, hi, value):
    box = QSpinBox()
    box.setRange(lo, hi)
    box.setValue(value)
    return box


class PrecisionDialog(QDialog):
    def __init__(self, studio):
        super().__init__(studio)
        self.studio, self.mesh = studio, studio.mesh
        self.next_path = self.future = None
        self.setWindowTitle("实物尺寸与贴图精度")
        self.resize(940, 710)
        self.tabs = QTabWidget()
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.status)
        self.record_charts = {k:r["value"] for k,r in self.mesh.records.items() if asset.is_chart(r["value"])}
        active = self.record_charts.get(studio.chart_name, {})
        p = policy(active.get("precision"))
        self.assign = {k:p[k].copy() for k in ("groups","components","regions")}
        self.options = self.scopes()
        self.dimensions_tab()
        self.density_tab(p)
        self.refresh_rules()
        self.tabs.setCurrentIndex(1 if "precision" in active else 0)
        self.timer = QTimer(self)
        self.timer.setInterval(70)
        self.timer.timeout.connect(self.poll)
        if "precision" in active:
            QTimer.singleShot(0, self.audit)

    def scopes(self):
        result = [("整个模型", None)]
        groups = self.mesh.meta["groups"]
        used = np.unique(self.mesh.data["polygon_groups"])
        result += [("分组  ·  "+groups[i], ("groups",groups[i])) for i in used]
        result += [("选区  ·  "+n, ("regions",n)) for n,r in self.mesh.records.items()
                   if isinstance(r["value"],dict) and r["value"].get("kind") == "surface-region/1"]
        result += [(f"分量  ·  {i}", ("components",str(i))) for i in range(self.studio.domain.parts[0])]
        return result

    def scope_box(self, include_all):
        box = QComboBox()
        for label, key in self.options[0 if include_all else 1:]:
            box.addItem(label, key)
        return box

    def faces(self):
        key = self.scope.currentData()
        if not key:
            return None
        kind, name = key
        if kind == "regions":
            return self.mesh.records[name]["value"]["faces"]
        if kind == "components":
            return self.studio.domain.component(int(name)).faces
        ids = self.mesh.data["polygon_groups"][self.mesh.face_polygons]
        return np.flatnonzero(ids == self.mesh.meta["groups"].index(name))

    def tab(self, name):
        widget = QWidget()
        self.tabs.addTab(widget, name)
        return QVBoxLayout(widget)

    def action(self, label, fn):
        def invoke():
            try:
                fn()
            except (ValueError, OSError, KeyError) as exc:
                self.status.setText(str(exc))
        return button(label, invoke)

    def dimensions_tab(self):
        layout = self.tab("实物尺寸")
        form = QFormLayout()
        self.scope = self.scope_box(True)
        self.display_unit = combo({"mm":"毫米","cm":"厘米","m":"米"})
        self.extent = QLabel()
        form.addRow("测量对象", row(self.scope,self.display_unit))
        form.addRow("坐标轴尺寸", self.extent)
        layout.addLayout(form)
        self.cal_mode = combo({"unit":"声明原始单位","axis":"按所选对象的一条轴校准","edge":"按两顶点间距校准"})
        self.source_unit = combo({"mm":"毫米","cm":"厘米","m":"米"})
        self.source_unit.setCurrentIndex(max(0,self.source_unit.findData(self.mesh.meta["unit"])))
        self.axis = combo({s:s.upper() for s in "xyz"})
        self.length = number(.000001,1e10,100.,6)
        edge = (getattr(self.studio,"last_pick",None) or {}).get("edge")
        a,b = (self.mesh.data["edges"][edge] if edge is not None else (0,min(1,len(self.mesh.xyz)-1)))
        self.v1,self.v2 = (integer(0,len(self.mesh.xyz)-1,int(v)) for v in (a,b))
        form = QFormLayout()
        form.addRow("校准方式", self.cal_mode)
        form.addRow("坐标的原始单位", self.source_unit)
        form.addRow("参考轴／顶点编号", row(self.axis,self.v1,self.v2))
        self.span = QLabel()
        form.addRow("当前参考长度",self.span)
        form.addRow("已知实长（mm）", self.length)
        layout.addLayout(form)
        note = QLabel("校准对整模等比生效。副本保留源几何、原始 UV、选区和材质样本。依赖旧尺寸的烘焙记录保存在原工程。")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addWidget(self.action("另存并打开校准副本…",self.calibrate))
        layout.addStretch()
        for item in (self.scope,self.display_unit,self.axis,self.cal_mode):
            item.currentIndexChanged.connect(self.show_dimensions)
        for item in (self.v1,self.v2):
            item.valueChanged.connect(self.show_dimensions)
        self.show_dimensions()

    def show_dimensions(self,*_):
        info = dimensions(self.mesh,self.faces())
        unit = self.display_unit.currentData()
        values = np.array(info["extentMm"])/MM[unit] if info["extentMm"] is not None else info["extent"]
        suffix = unit if info["extentMm"] is not None else "源坐标（单位待校准）"
        self.extent.setText("    ".join(f"{a}  {v:,.5g}" for a,v in zip("XYZ",values))+"   "+suffix)
        mode = self.cal_mode.currentData()
        self.source_unit.setEnabled(mode=="unit")
        self.axis.setEnabled(mode=="axis")
        self.v1.setEnabled(mode=="edge")
        self.v2.setEnabled(mode=="edge")
        self.length.setEnabled(mode!="unit")
        if mode=="unit":
            self.span.setText("—")
        else:
            length=info["extent"]["xyz".index(self.axis.currentData())] if mode=="axis" else float(
                np.linalg.norm(self.mesh.xyz[self.v1.value()]-self.mesh.xyz[self.v2.value()]))
            unit=info["unit"]
            self.span.setText(f"{length*MM[unit]:,.5g} mm" if unit in MM else f"{length:,.5g} 源坐标单位")

    def calibrate(self):
        mode = self.cal_mode.currentData()
        args = {"unit":self.source_unit.currentData()} if mode=="unit" else {"length_mm":self.length.value()}
        if mode=="axis":
            args.update(axis=self.axis.currentData(), span_faces=self.faces())
        if mode=="edge":
            args["vertices"]=[self.v1.value(),self.v2.value()]
        destination,_=QFileDialog.getSaveFileName(self,"保存校准副本",self.studio.path.stem+"-metric.surfasset","表面资产 (*.surfasset)")
        if destination:
            path=Path(destination)
            require(path.resolve()!=self.studio.path.resolve(),"请给校准副本使用不同的文件名")
            def work():
                asset.save(calibrated(self.mesh,**args),path)
                return path
            def saved(new_path):
                self.next_path = new_path
                self.accept()
            self.run("正在保存尺寸校准副本…",work,saved)

    def density_tab(self,p):
        layout = self.tab("贴图精度")
        form = QFormLayout()
        self.rates=[integer(1,65536,n) for n in p["rates"]]
        form.addRow("目标（像素/米）",row(*[w for i,r in enumerate(self.rates) for w in (QLabel(TITLES[i]),r)]))
        self.default = QComboBox()
        self.default.addItems(TITLES)
        self.default.setCurrentIndex(p["defaultTier"]-1)
        self.cap=combo({n:str(n)+" × "+str(n) for n in ATLAS_SIZES})
        self.cap.setCurrentIndex(self.cap.findData(p["maxSize"]))
        self.gutter=integer(1,32,p["gutter"])
        form.addRow("默认等级",row(self.default,QLabel("图集上限"),self.cap,QLabel("岛边距（px）"),self.gutter))
        self.part=self.scope_box(False)
        self.level=QComboBox()
        self.level.addItems(TITLES)
        form.addRow("局部等级",row(self.part,self.level,self.action("指定",self.set_tier),self.action("恢复继承",self.unset_tier)))
        self.rules=QLabel()
        self.rules.setWordWrap(True)
        form.addRow("已指定",self.rules)
        layout.addLayout(form)
        self.chart=QComboBox()
        self.chart.addItem("模型原始 UV",None)
        for name in self.record_charts:
            self.chart.addItem(name,name)
        self.chart.setCurrentIndex(max(0,self.chart.findData(self.studio.chart_name)))
        self.width,self.height = integer(1,65536,1024),integer(1,65536,1024)
        def chart_size():
            chart=self.record_charts.get(self.chart.currentData(),{})
            paint=self.mesh.records.get(self.studio.paint_name,{}).get("value",{})
            size=paint.get("size") if paint.get("chart")==self.chart.currentData() else None
            size=size or chart.get("resolution",1024)
            self.width.setValue(size)
            self.height.setValue(size)
        self.chart.currentIndexChanged.connect(chart_size)
        chart_size()
        layout.addWidget(row(self.chart,QLabel("实际贴图宽 × 高"),self.width,self.height,self.action("测量现有 UV",self.audit)))
        self.output=QLineEdit("分级精度 UV")
        layout.addWidget(row(QLabel("新图集名称"),self.output,self.action("试算分配",lambda:self.plan(False)),
                             self.action("生成达标图集",lambda:self.plan(True))))
        self.table=QTableWidget(0,7)
        self.table.setHorizontalHeaderLabels(["表面","等级","目标 px/m","最低 px/m","面积加权均值","缺 UV 面数","结果"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table,1)
        for widget in (*self.rates,self.width,self.height,self.gutter):
            widget.valueChanged.connect(self.invalidate_report)
        for widget in (self.cap,self.default,self.chart):
            widget.currentIndexChanged.connect(self.invalidate_report)

    def invalidate_report(self,*_):
        self.table.setRowCount(0)
        self.status.setText("设置已改变，请重新测量或试算。")

    def set_tier(self):
        kind,name=self.part.currentData()
        self.assign[kind][name]=self.level.currentIndex()+1
        self.refresh_rules()

    def unset_tier(self):
        kind,name=self.part.currentData()
        self.assign[kind].pop(name,None)
        self.refresh_rules()

    def refresh_rules(self):
        text="　".join(f"{n} · {t} 级" for key in self.assign for n,t in self.assign[key].items())
        self.rules.setText(text or "全部表面继承默认等级")
        self.table.setRowCount(0)

    def settings(self):
        return policy(dict(self.assign,rates=[r.value() for r in self.rates],
                           maxSize=self.cap.currentData(),gutter=self.gutter.value(),defaultTier=self.default.currentIndex()+1))

    def show_report(self,report):
        rows=report["surfaces"]
        self.table.setRowCount(len(rows))
        for i,r in enumerate(rows):
            values=(r["surface"],r["tier"],r["targetPxM"],f'{r["minPxM"]:,.2f}',f'{r["meanPxM"]:,.2f}',
                    r["missingFaces"],"达标" if r["passed"] else "不足")
            for j,v in enumerate(values):
                self.table.setItem(i,j,QTableWidgetItem(str(v)))
        size=report["size"]
        label=f"{size} × {size}" if isinstance(size,int) else " × ".join(map(str,size))
        self.status.setText(label+" px　"+("全部表面达标" if report["passed"] else "存在不足，见表内读数。可提高图集上限、拆分模型或调整等级。"))

    def audit(self):
        p=self.settings()
        at=self.record_charts.get(self.chart.currentData())
        size=[self.width.value(),self.height.value()]
        self.run("正在测量现有 UV…",lambda:measure(self.mesh,at,p,size),self.show_report)

    def plan(self,commit):
        p=self.settings()
        name=self.output.text().strip()
        if commit:
            require(name and name not in self.mesh.records,"请使用尚未使用的图集名称")
        def finished(data):
            chart,report=data
            if commit and report["passed"]:
                self.mesh.records={**self.mesh.records,name:{"source":"physical texel density","value":chart}}
                self.studio.dirty=True
                self.studio.agent_panel.reset()
                self.studio.refresh_records()
                self.studio.chart_name,self.studio.paint_name=name,None
                self.studio.display_material()
                self.record_charts[name]=chart
                self.chart.addItem(name,name)
                self.chart.setCurrentIndex(self.chart.count()-1)
            self.show_report(report)
            if commit and report["passed"]:
                self.status.setText(f"已生成「{name}」。打开「材质样本 → 绑定与烘焙」即可使用。")
        self.run("正在按实物尺寸展开并测量…",lambda:propose(self.mesh,p),finished)

    def run(self,label,fn,done):
        require(self.future is None,"请等待当前计算完成")
        self.status.setText(label)
        self.tabs.setEnabled(False)
        self.finished_task=done
        self.future=self.studio.pool.submit(fn)
        self.timer.start()

    def poll(self):
        if self.future is None or not self.future.done():
            return
        future,self.future=self.future,None
        self.timer.stop()
        self.tabs.setEnabled(True)
        try:
            self.finished_task(future.result())
        except Exception as exc:
            self.status.setText(str(exc))

    def reject(self):
        if self.future is None:
            super().reject()

    def closeEvent(self,event):
        if self.future is None:
            super().closeEvent(event)
        else:
            event.ignore()
