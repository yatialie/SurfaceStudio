"""Reusable editor for a recipe stroke on a selected surface's projected outline."""
import json

import numpy as np
from PySide6.QtCore import Qt,QPointF,QRectF
from PySide6.QtGui import QColor,QPainter,QPen,QPolygonF
from PySide6.QtWidgets import (QComboBox,QDialog,QDialogButtonBox,QDoubleSpinBox,QFormLayout,QHBoxLayout,
                               QLabel,QLineEdit,QPushButton,QScrollArea,QVBoxLayout,QWidget)

from .sections import direction
from .weathering import wipe_pass


class StrokePad(QWidget):
    def __init__(self):
        super().__init__();self.path=[];self.faces=[];self.aspect=1.;self.setMinimumSize(270,170)

    def bounds(self):
        w=min(self.width()-16,(self.height()-16)*self.aspect);h=w/self.aspect
        return QRectF((self.width()-w)/2,(self.height()-h)/2,w,h)

    def paintEvent(self,_):
        painter=QPainter(self);painter.fillRect(self.rect(),QColor("#1f272a"));r=self.bounds()
        def point(xy):return QPointF(r.left()+xy[0]*r.width(),r.bottom()-xy[1]*r.height())
        painter.setPen(Qt.PenStyle.NoPen);painter.setBrush(QColor("#617371"))
        for f in self.faces:painter.drawPolygon(QPolygonF([point(x) for x in f]))
        painter.setPen(QPen(QColor("#ffa852"),3));painter.setBrush(QColor("#ffa852"))
        for a,b in zip(self.path,self.path[1:]):painter.drawLine(point(a),point(b))
        for a in self.path:painter.drawEllipse(point(a),3,3)

    def mousePressEvent(self,event):
        r=self.bounds();p=event.position()
        if event.button()==Qt.MouseButton.LeftButton and r.contains(p) and len(self.path)<128:
            self.path.append([round((p.x()-r.left())/r.width(),6),round((r.bottom()-p.y())/r.height(),6)])
            self.update()


class WipeEditor(QDialog):
    def __init__(self,mesh,options,targets,name,initial=None,parent=None):
        super().__init__(parent);self.mesh=mesh;self.options=options;self.result_spec=None
        self.setWindowTitle("擦拭路径");root=QHBoxLayout(self);left=QVBoxLayout();root.addLayout(left,2);side=QVBoxLayout();root.addLayout(side,1)
        form=QFormLayout();left.addLayout(form)
        self.name=QLineEdit(name);form.addRow("记录名",self.name)
        self.region=QComboBox();self.region.addItems(targets);form.addRow("作用面集",self.region)
        self.protect=initial.get("protectPrint",True) if initial else True
        self.normal=QLineEdit(json.dumps(initial["wipeNormal"] if initial else [0,1,0]));form.addRow("投影法线 XYZ",self.normal)
        self.up=QLineEdit(json.dumps(initial["wipeUp"] if initial else [0,0,-1]));form.addRow("图中向上 XYZ",self.up)
        if initial and len(initial["targets"])>1:
            self.region.insertItem(0," + ".join(initial["targets"]),initial["targets"]);self.region.setCurrentIndex(0)
        elif initial:self.region.setCurrentText(initial["targets"][0])
        self.pad=StrokePad();self.pad.path=list(initial["wipePath"]) if initial else []
        left.addWidget(QLabel("在投影面上按顺序点击擦拭路径点"));left.addWidget(self.pad,1)
        undo=QPushButton("撤回末点");undo.clicked.connect(self.undo);left.addWidget(undo)
        right=QFormLayout();side.addLayout(right)
        def field(label,value,lo,hi):
            box=QDoubleSpinBox();box.setRange(lo,hi);box.setDecimals(2);box.setValue(value);right.addRow(label,box);return box
        self.width=field("布宽 mm",initial["lineWidthMm"] if initial else 26,.03,10000)
        self.pressure=field("接触强度",initial["opacity"] if initial else .92,0,1)
        self.sheen=field("抛光强度",initial["sheen"] if initial else .18,0,1)
        self.fiber=field("纤维间距 mm",initial["fiberMm"] if initial else 1.2,.03,1000)
        self.seed=initial["seed"] if initial else 17
        scroll=QScrollArea();scroll.setWidgetResizable(True);container=QWidget();fields=QFormLayout(container)
        scroll.setWidget(container);side.addWidget(QLabel("各层清除率（0–1）"));side.addWidget(scroll,1);self.fractions={}
        for k,v in options.items():
            box=QDoubleSpinBox();box.setRange(0,1);box.setSingleStep(.1)
            default={"film":.95,"rim":.62,"grains":.28}.get(v.get("sediment"),.65 if v["effect"]=="stain" else .4)
            box.setValue(initial["removes"].get(k,0) if initial else default)
            fields.addRow(k,box);self.fractions[k]=box
        self.error=QLabel();self.error.setWordWrap(True);left.addWidget(self.error)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.commit);buttons.rejected.connect(self.reject);side.addWidget(buttons)
        self.region.currentTextChanged.connect(self.project);self.up.editingFinished.connect(self.project)
        self.normal.editingFinished.connect(self.project);self.project()

    def undo(self):
        if self.pad.path:self.pad.path.pop();self.pad.update()

    def project(self,*_):
        try:
            normal=direction(json.loads(self.normal.text()));vertical=np.asarray(json.loads(self.up.text()),float)
            vertical=direction(vertical-normal*(vertical@normal));basis=np.column_stack((np.cross(vertical,normal),vertical))
            targets=self.region.currentData() or [self.region.currentText()]
            ids=np.unique(np.concatenate([self.mesh.records[k]["value"]["faces"] for k in targets]));p=self.mesh.xyz[self.mesh.triangles[ids]]@basis
            lo=p.min((0,1));size=np.ptp(p,axis=(0,1))
            if size.min()<=1e-9:raise ValueError("投影面退化，请更换方向")
            self.pad.faces=(p-lo)/size;self.pad.aspect=float(np.clip(size[0]/size[1],.15,8));self.error.clear()
            return True
        except (ValueError,TypeError,KeyError) as exc:self.pad.faces=[];self.error.setText(str(exc));return False
        finally:self.pad.update()

    def commit(self):
        if not self.project():return
        try:
            vals={k:b.value() for k,b in self.fractions.items() if b.value()>0}
            self.result_spec=wipe_pass(self.region.currentData() or [self.region.currentText()],vals,self.pad.path,json.loads(self.normal.text()),
                json.loads(self.up.text()),self.width.value(),self.pressure.value(),self.sheen.value(),self.seed,self.fiber.value(),self.protect)
            if not self.name.text().strip():raise ValueError("请填写记录名")
            self.accept()
        except (TypeError,ValueError) as exc:self.error.setText(str(exc))
