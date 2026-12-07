"""Desktop controls for repeatable timber assignments and paired-edge inspection."""
import json
import copy
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor,QImage,QPixmap
from PySide6.QtWidgets import (QColorDialog,QComboBox,QDialog,QDialogButtonBox,QDoubleSpinBox,QFormLayout,QHBoxLayout,
    QLabel,QLineEdit,QMessageBox,QPushButton,QSlider,QSpinBox,QTableWidget,QTableWidgetItem,QTabWidget,QVBoxLayout,QWidget)
from . import asset
from .prop_geometry import millimetres,geometry,ids_for
from .timber import bake,part_ids,StockLayout
from .timber_seams import inspect,projection
from .timber_layers import CONTROLS,MAP_ROLES,settings


class BindingDialog(QDialog):
    def __init__(self,studio,key):
        super().__init__(studio);self.mesh=copy.copy(studio.mesh);self.mesh.records=studio.mesh.records.copy()
        self.created={}
        self.setWindowTitle("实木绑定与分层 PBR");self.resize(1050,570)
        v=self.mesh.records.get(key,{}).get("value",{});recipe=v.get("timberRecipe",{})
        root=QVBoxLayout(self);form=QFormLayout();root.addLayout(form)
        self.base=QComboBox();self.base.addItem("新建中性底材","");self.source=QComboBox();self.height=QComboBox();self.height.addItem("")
        self.source.addItem("程序生成连续木色","")
        self.chart=QComboBox();self.chart.addItem("自动建立图集","")
        self.tier=QComboBox()
        for i,r in enumerate((4096,2048,1024),1):self.tier.addItem(f"{i} 级 · {r} 像素/米",i)
        self.tier.setCurrentIndex(1)
        self.parts=["*"]
        for k,r in self.mesh.records.items():
            val=r["value"]
            if not isinstance(val,dict):continue
            if asset.is_paint(val) and val.get("kind") in ("prop-paint/1","prop-paint/2"):self.base.addItem(k,k)
            if asset.is_chart(val) and val.get("kind") in ("surface-atlas/1","surface-atlas/2"):self.chart.addItem(k,k)
            if val.get("kind")=="surface-region/1":self.parts.append(k)
            if val.get("kind")=="texture-source/1":
                if "albedo" in val["maps"]:self.source.addItem(k,k)
                if "height" in val["maps"] and isinstance(val.get("provenance"),dict) and "heightRangeMm" in val["provenance"]:self.height.addItem(k)
        def offer(label,faces):
            name=label
            while name in self.mesh.records and not np.array_equal(self.mesh.records[name]["value"].get("faces",[]),faces):
                name+="·"
            if name not in self.mesh.records:
                self.created[name]={"source":"Viewport selection","value":{"kind":"surface-region/1","faces":np.asarray(faces,dtype="<u4"),"basis":"original-faces","ids":[]}}
                self.mesh.records[name]=self.created[name];self.parts.append(name)
        selected=getattr(studio,"selection",None)
        if selected is not None and not selected.whole:offer("当前分量",selected.faces)
        pick=getattr(studio,"last_pick",{}) or {}
        face=pick.get("face",-1)
        if isinstance(face,(int,np.integer)) and 0<=face<len(self.mesh.triangles):
            g=geometry(self.mesh)
            for kind,label in [("component","拾取分量"),("facet","拾取连续面")]:
                idx=int(g[kind][face]);offer(f"{label}-{idx}",ids_for(self.mesh,kind,[idx]))
        self.base.setCurrentIndex(max(0,self.base.findData(recipe.get("base",key))))
        self.source.setCurrentIndex(max(0,self.source.findData(recipe.get("source",""))))
        self.chart.setCurrentIndex(max(0,self.chart.findData(recipe.get("chart",getattr(studio,"chart_name",None)))))
        self.height.setCurrentText(recipe.get("heightSource",""))
        self.name=QLineEdit(key if recipe else "分层实木")
        self.mode=QComboBox();self.mode.addItem("分层 PBR",True);self.mode.addItem("旧版亮度推导",False)
        self.mode.setCurrentIndex(1 if recipe and "pbrLayers" not in recipe else 0)
        for title,widget in [("制作流程",self.mode),("基础材质",self.base),("中性底材使用的图集",self.chart),("自动建图的物理精度",self.tier),("成品名称",self.name)]:
            form.addRow(title,widget)
        self.tabs=QTabWidget();root.addWidget(self.tabs,1)
        part_tab=QWidget();self.tabs.addTab(part_tab,"木料与坐标")
        part_layout=QVBoxLayout(part_tab);base_form=QFormLayout();part_layout.addLayout(base_form)
        base_form.addRow("木色来源（图源纵向为顺纹）",self.source)
        base_form.addRow("已有全图高度（可选）",self.height)
        self.table=QTableWidget(0,9)
        self.table.setHorizontalHeaderLabels(["构件面集","顺纹轴 XYZ","髓心 XYZ · mm","宽度 mm","长度 mm","起始偏移 UV","风化 0–1","同一木料名","平面截段 JSON"])
        part_layout.addWidget(self.table)
        bar=QHBoxLayout();part_layout.addLayout(bar)
        for title,action in [("添加木料",lambda:self.add({})),("移除当前行",self.remove),("编辑平面对接",self.edit_sections)]:
            b=QPushButton(title);b.clicked.connect(action);bar.addWidget(b)
        bar.addStretch()
        self.fields={};self.map_inputs={}
        cfg=settings(recipe.get("pbrLayers",{}))
        for section,title in (("color","木色"),("pores","木孔与法线"),("surface","裸木粗糙度"),("coat","表面清漆")):
            tab=QWidget();self.tabs.addTab(tab,title);controls=QFormLayout(tab)
            if section=="color":
                self.tint=cfg[section]["tint"];self.tint_button=QPushButton(self.tint)
                self.tint_button.clicked.connect(self.pick_tint);controls.addRow("木色乘色",self.tint_button)
            for field,(label,lo,hi,default) in CONTROLS[section].items():
                if field=="seed":
                    spin=QSpinBox();spin.setRange(lo,hi)
                else:
                    spin=QDoubleSpinBox();spin.setDecimals(3);spin.setRange(lo,hi);spin.setSingleStep(.01 if hi<=2 else .1)
                spin.setValue(cfg[section][field]);self.fields[section,field]=spin;controls.addRow(label,spin)
            for (layer,field),role in MAP_ROLES.items():
                if layer!=section:continue
                cb=QComboBox();cb.addItem("程序生成" if role!="coverage" else "整块木料","")
                for k,r in self.mesh.records.items():
                    item=r["value"]
                    if isinstance(item,dict) and item.get("kind")=="texture-source/1" and role in item["maps"]:cb.addItem(k,k)
                cb.setCurrentIndex(max(0,cb.findData(cfg[layer].get(field,""))))
                self.map_inputs[layer,field]=cb
                controls.addRow({"height":"独立高度图","roughness":"独立粗糙度图","coverage":"清漆覆盖蒙版"}[role],cb)
        self.go=QPushButton("烘焙实木");root.addWidget(self.go);self.go.clicked.connect(self.check)
        for spec in recipe.get("pieces",[{}]):self.add(spec)
        for widget in (self.base,self.chart,self.mode,self.source,*self.map_inputs.values()):
            widget.currentIndexChanged.connect(self.sync_controls)
        self.sync_controls()

    def pick_tint(self):
        c=QColorDialog.getColor(QColor(self.tint),self,"木色乘色")
        if c.isValid():self.tint=c.name();self.tint_button.setText(self.tint)

    def sync_controls(self,*_):
        layered=self.mode.currentData()
        for i in range(1,self.tabs.count()):self.tabs.setTabEnabled(i,layered)
        self.chart.setEnabled(not self.base.currentData())
        self.tier.setEnabled(layered and not self.base.currentData() and not self.chart.currentData())
        self.go.setEnabled(layered or bool(self.source.currentData()))
        proc_color=not self.source.currentData()
        for key in ("ringMm","seed"):self.fields["color",key].setEnabled(proc_color)
        for section,keys in (("pores",("widthMm","lengthMm","seed")),("surface",("roughness","variation","scaleMm","seed")),("coat",("roughness","variation","scaleMm","seed"))):
            for k in keys:self.fields[section,k].setEnabled(not self.map_inputs[section,"map"].currentData())

    def add(self,spec):
        i=self.table.rowCount();self.table.insertRow(i);part=QComboBox();part.addItems(self.parts)
        part.setCurrentText(spec.get("part","*"));self.table.setCellWidget(i,0,part)
        source=self.mesh.records.get(self.source.currentText(),{}).get("value",{})
        width=source.get("widthMm",250)
        vals=[spec.get("axis",[0,1,0]),spec.get("originMm",[0,0,0]),spec.get("widthMm",width),
              spec.get("lengthMm",width),spec.get("phase",[0,0]),spec.get("weather",.2),spec.get("stock",""),spec.get("sections","")]
        for col,v in enumerate(vals,1):
            if isinstance(v,list):v=", ".join(str(x) for x in v)
            elif isinstance(v,dict):v=json.dumps(v,ensure_ascii=False,separators=(",",":"))
            self.table.setItem(i,col,QTableWidgetItem(str(v)))
        def set_origin():
            r=self.table.indexAt(part.pos()).row()
            if r<0:return
            mesh=self.mesh;name=part.currentText()
            pts=mesh.xyz if name=="*" else mesh.xyz[mesh.triangles[mesh.records[name]["value"]["faces"]]].reshape(-1,3)
            center=(pts.min(0)*.58+pts.max(0)*.42)*millimetres(mesh)
            self.table.item(r,2).setText(", ".join(f"{x:.3f}" for x in center))
        part.currentTextChanged.connect(set_origin)
        if not spec:set_origin()

    def edit_sections(self):
        row=self.table.currentRow()
        if row<0:return
        cell=self.table.item(row,8)
        try:sections=json.loads(cell.text()) if cell.text().strip() else {}
        except ValueError as exc:QMessageBox.warning(self,"平面对接",str(exc));return
        dialog=QDialog(self);dialog.setWindowTitle("平面对接 · 沿轴正向排列");dialog.resize(820,320)
        layout=QVBoxLayout(dialog);form=QFormLayout();layout.addLayout(form)
        fmt=lambda v:", ".join(str(x) for x in v)
        axis=QLineEdit(fmt(sections.get("axis",[0,1,0])));form.addRow("切面法向 XYZ",axis)
        table=QTableWidget(0,8);table.setHorizontalHeaderLabels(["切面位置 mm","后段木料名","顺纹轴","髓心 mm","宽 mm","长 mm","偏移 UV","风化"])
        layout.addWidget(table)
        def append(cut=0,profile=None):
            val=profile or {};i=table.rowCount();table.insertRow(i)
            defaults=[self.table.item(row,k).text() for k in range(1,7)]
            fields=[cut,val.get("stock",""),fmt(val["axis"]) if "axis" in val else defaults[0],
                    fmt(val["originMm"]) if "originMm" in val else defaults[1],
                    val.get("widthMm",defaults[2]),val.get("lengthMm",defaults[3]),
                    fmt(val["phase"]) if "phase" in val else defaults[4],val.get("weather",defaults[5])]
            for j,x in enumerate(fields):table.setItem(i,j,QTableWidgetItem(str(x)))
        for cut,v in zip(sections.get("cutsMm",[]),sections.get("profiles",[])):append(cut,v)
        bar=QHBoxLayout();layout.addLayout(bar)
        for title,fn in [("添加截段",lambda:append()),("删除截段",lambda:table.removeRow(table.currentRow()) if table.currentRow()>=0 else None)]:
            btn=QPushButton(title);btn.clicked.connect(fn);bar.addWidget(btn)
        ok=QPushButton("应用");bar.addWidget(ok)
        def apply():
            try:
                vec=lambda text:[float(x) for x in text.replace("，",",").split(",")]
                axis_value=vec(axis.text());cuts=[];profiles=[]
                for i in range(table.rowCount()):
                    v=[table.item(i,j).text() for j in range(8)]
                    cuts.append(float(v[0]));value=dict(axis=vec(v[2]),originMm=vec(v[3]),widthMm=float(v[4]),
                        lengthMm=float(v[5]),phase=vec(v[6]),weather=float(v[7]))
                    if v[1]:value["stock"]=v[1]
                    profiles.append(value)
                value=dict(axis=axis_value,cutsMm=cuts,profiles=profiles)
                StockLayout([dict(sections=value)])
                cell.setText(json.dumps(value,ensure_ascii=False,separators=(",",":")) if cuts else "")
                dialog.accept()
            except (ValueError,KeyError,TypeError) as exc:QMessageBox.warning(dialog,"截段参数",str(exc))
        ok.clicked.connect(apply);dialog.exec()

    def remove(self):
        if self.table.currentRow()>=0:self.table.removeRow(self.table.currentRow())

    def check(self):
        try:
            pieces=[]
            for i in range(self.table.rowCount()):
                txt=[self.table.item(i,j).text().strip() for j in range(1,9)]
                def vec(j):return [float(x) for x in txt[j].replace("，",",").split(",")]
                spec=dict(part=self.table.cellWidget(i,0).currentText(),axis=vec(0),originMm=vec(1),widthMm=float(txt[2]),
                          lengthMm=float(txt[3]),phase=vec(4),weather=float(txt[5]))
                if txt[6]:spec["stock"]=txt[6]
                if txt[7]:spec["sections"]=json.loads(txt[7])
                pieces.append(spec)
            if not pieces:raise ValueError("请至少添加一块木料")
            part_ids(self.mesh,pieces);StockLayout(pieces)
            self.recipe=dict(pieces=pieces)
            if self.base.currentData():self.recipe["base"]=self.base.currentData()
            elif self.chart.currentData():self.recipe["chart"]=self.chart.currentData()
            elif self.mode.currentData():self.recipe["precision"]={"defaultTier":self.tier.currentData()}
            if self.source.currentData():self.recipe["source"]=self.source.currentData()
            if self.mode.currentData():
                layers={section:{k:self.fields[section,k].value() for k in fields} for section,fields in CONTROLS.items()}
                layers["color"]["tint"]=self.tint
                for (section,key),cb in self.map_inputs.items():
                    if cb.currentData():layers[section][key]=cb.currentData()
                self.recipe["pbrLayers"]=settings(layers)
            if self.height.currentText():self.recipe["heightSource"]=self.height.currentText()
            if self.name.text().strip()==self.recipe.get("base"):raise ValueError("成品与基础材质需要使用不同名称")
        except (ValueError,KeyError,TypeError) as exc:QMessageBox.warning(self,"木料参数",str(exc));return
        self.accept()


class HeatImage(QLabel):
    def mousePressEvent(self,event):
        x,y=int(event.position().x()),int(event.position().y())
        if 0<=x<self.pick.width and 0<=y<self.pick.height:
            self.clicked(self.pick.getpixel((x,y)))


class HeatDialog(QDialog):
    def __init__(self,studio,report):
        super().__init__(studio);self.setWindowTitle("接缝热图");self.report=report;self.mesh=studio.mesh
        root=QVBoxLayout(self);bar=QHBoxLayout();root.addLayout(bar)
        self.level=QComboBox();self.level.addItems([str(x) for x in report["levels"]])
        self.angle=QSlider(Qt.Orientation.Horizontal);self.angle.setRange(-180,180);self.angle.setValue(32)
        bar.addWidget(QLabel("贴图尺寸"));bar.addWidget(self.level);bar.addWidget(QLabel("旋转"));bar.addWidget(self.angle)
        self.view=HeatImage();self.view.clicked=self.select;self.view.setFixedSize(540,540);root.addWidget(self.view)
        root.addWidget(QLabel("蓝：构件接头　绿：低色差　橙／红：颜色或粗糙度差　紫：法线偏差"))
        self.details=QLabel();root.addWidget(self.details)
        self.level.currentIndexChanged.connect(self.redraw);self.angle.valueChanged.connect(self.redraw);self.redraw()

    def redraw(self):
        idx=self.level.currentIndex()
        img,self.view.pick=projection(self.mesh,self.report,idx,self.angle.value())
        q=QImage(img.tobytes(),img.width,img.height,3*img.width,QImage.Format.Format_RGB888).copy()
        self.view.setPixmap(QPixmap.fromImage(q));self.select(0)

    def select(self,index):
        if not index:
            row=self.report["summary"][self.level.currentIndex()]
            val=row["colorP95"];score="—" if val is None else f"{val:.2f}"
            self.details.setText(f"同料平滑 UV 接边 {row['smoothWoodCuts']} 条　色差 P95 {score}　点击边线查看各级误差")
            return
        e=self.report["edges"][index-1];kind={"joint":"构件接头","uv":"UV 接边","normal":"法线接边"}[e["kind"]]
        lines=[f"{kind}　边 {e['id']}　原面 {e['faces']}　（以下为沿边采样最大差）"]
        for size,(color,rough,normal) in zip(self.report["levels"],e["levels"]):
            lines.append(f"{size}²　底色 {color:.1f}　粗糙度 {rough:.1f}　额外法线角 {normal:.1f}°")
        self.details.setText("\n".join(lines))


def open_timber(studio,key,action,tab=0):
    if not key and action=="seams":return
    if action=="seams":
        studio.submit("正在采样三维共享边…",lambda:inspect(studio.mesh,key),lambda r:HeatDialog(studio,r).exec())
        return
    dialog=BindingDialog(studio,key)
    if dialog.mode.currentData():dialog.tabs.setCurrentIndex(tab)
    if not dialog.exec():return
    name=dialog.name.text().strip()
    def done(_):
        studio.dirty=True;studio.agent_panel.reset();studio.refresh_records();studio.focus_material(name)
        studio.status.setText("实木材质已烘焙，可打开接缝热图或保存资产")
    def run():
        stage=copy.copy(studio.mesh);stage.records=studio.mesh.records.copy()
        for piece in dialog.recipe["pieces"]:
            k=piece["part"]
            if k in dialog.created:stage.records[k]=dialog.created[k]
        result=bake(stage,dialog.recipe,name)
        studio.mesh.records=stage.records
        return result
    studio.submit("正在烘焙实木及跨岛边缘…",run,done)

