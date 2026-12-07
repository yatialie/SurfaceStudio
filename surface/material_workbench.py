"""Inspect the actual source maps, masks and editable order of the current material stack."""
from io import BytesIO

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import (QComboBox,QDialog,QDoubleSpinBox,QHBoxLayout,QInputDialog,QLabel,QListWidget,QListWidgetItem,
                              QPlainTextEdit,QPushButton,QVBoxLayout,QWidget)

from . import asset
from .material_preview import render


class MaterialWorkbench(QDialog):
    def __init__(self,studio):
        super().__init__(studio);self.mesh=studio.mesh;self.action=None;self.edits={}
        self.setWindowTitle("Agent 材质工作台");self.resize(900,600)
        root=QVBoxLayout(self);top=QHBoxLayout();root.addLayout(top);top.addWidget(QLabel("材质"))
        self.paints=QComboBox();self.paints.addItems([k for k,r in self.mesh.records.items() if asset.is_paint(r["value"]) and r["value"].get("kind","").startswith("prop-paint")])
        if studio.paint_name:self.paints.setCurrentText(studio.paint_name)
        top.addWidget(self.paints,1)
        for title,action in [("定位印刷","print"),("印刷远近检查","print-review"),("木材分层与绑定","timber"),("接缝热图","seams")]:
            btn=QPushButton(title);btn.clicked.connect(lambda checked=False,a=action:self.choose(a));top.addWidget(btn)
            if action=="print-review":self.print_review=btn
        layout=QHBoxLayout();root.addLayout(layout,1);left=QVBoxLayout();right=QVBoxLayout();layout.addLayout(left,2);layout.addLayout(right,3)
        self.layer_label=QLabel("图层（从底到顶）");left.addWidget(self.layer_label);self.layers=QListWidget();left.addWidget(self.layers,2)
        self.wood_list=QListWidget();left.addWidget(self.wood_list,2)
        for title,mode in (("木色","底色"),("木孔与纤维高度","法线"),("裸木打磨反光","粗糙度"),("透明漆膜","清漆粗糙度")):
            item=QListWidgetItem(title);item.setData(Qt.ItemDataRole.UserRole,mode);self.wood_list.addItem(item)
        self.wood_list.itemClicked.connect(lambda item:self.modes.setCurrentText(item.data(Qt.ItemDataRole.UserRole)))
        self.wood_list.itemDoubleClicked.connect(lambda *_:self.choose("timber"))
        controls=QHBoxLayout();left.addLayout(controls)
        for label,step in (("上移",-1),("下移",1)):
            b=QPushButton(label);b.clicked.connect(lambda checked=False,d=step:self.move(d));controls.addWidget(b)
        self.strength=QDoubleSpinBox();self.strength.setRange(0,100);self.strength.setSuffix(" %");controls.addWidget(QLabel("强度"));controls.addWidget(self.strength)
        tools=QHBoxLayout();left.addLayout(tools)
        self.split=QPushButton("拆分干燥沉积");self.wipe=QPushButton("新建／编辑擦拭")
        tools.addWidget(self.split);tools.addWidget(self.wipe)
        self.split.clicked.connect(self.split_selected);self.wipe.clicked.connect(self.edit_wipe)
        self.stack_widgets=[layout.itemAt(i).widget() for layout in (controls,tools) for i in range(layout.count())]
        self.grains=QComboBox();self.grains.addItem("颗粒分布 · 随机成簇","clustered")
        self.grains.addItem("颗粒分布 · 分格散布","stratified");left.addWidget(self.grains)
        self.grains.currentIndexChanged.connect(self.change_grains)
        left.addWidget(QLabel("嵌入图源"));self.sources=QListWidget();left.addWidget(self.sources,1)
        for name,r in self.mesh.records.items():
            v=r["value"]
            if isinstance(v,dict) and v.get("kind")=="texture-source/1":
                for role in v["maps"]:
                    item=QListWidgetItem(f"{name} · {role}");item.setData(Qt.ItemDataRole.UserRole,(name,role));self.sources.addItem(item)
        self.modes=QComboBox();self.modes.addItems(["三维材质","底色","粗糙度","金属度","环境遮蔽","法线","附加高度","合成总高度","清漆强度","清漆粗糙度","总损耗","当前层遮罩","图源"])
        right.addWidget(self.modes);self.image=QLabel();self.image.setMinimumSize(330,330);self.image.setAlignment(Qt.AlignmentFlag.AlignCenter);right.addWidget(self.image,1)
        self.info=QLabel();self.info.setWordWrap(True);right.addWidget(self.info)
        self.brief=QPlainTextEdit();self.brief.setMaximumHeight(76)
        self.brief.setPlaceholderText("描述使用环境、污渍的位置、掉漆程度和需要保留的表面。");root.addWidget(self.brief)
        bottom=QHBoxLayout();root.addLayout(bottom)
        for label,cmd in (("发送给 Agent","agent"),("导入图源","import"),("应用并重烘焙","bake"),("导出 PBR 贴图包","export"),("关闭","close")):
            btn=QPushButton(label);btn.clicked.connect(lambda checked=False,a=cmd:self.choose(a));bottom.addWidget(btn)
            if cmd=="bake":self.bake=btn
            if cmd=="export":self.export=btn
        self.layers.currentItemChanged.connect(self.layer_changed);self.strength.valueChanged.connect(self.set_strength)
        self.sources.itemClicked.connect(lambda *_:self.modes.setCurrentText("图源"));self.sources.currentRowChanged.connect(self.update_image)
        self.modes.currentIndexChanged.connect(self.update_image);self.paints.currentIndexChanged.connect(self.reload)
        self.reload()

    def value(self):
        return self.mesh.records.get(self.paints.currentText(),{}).get("value",{})

    def reload(self,*_):
        self.layers.blockSignals(True);self.layers.clear();self.edits={};self.drafts={};v=self.value()
        layered=v.get("application")=="base" and "pbrLayers" in v.get("timberRecipe",{})
        self.wood_list.setVisible(layered);self.layers.setVisible(not layered)
        for widget in self.stack_widgets:widget.setVisible(not layered)
        self.layer_label.setText("木材 PBR 层（双击编辑）" if layered else "图层（从底到顶）")
        for name in v.get("stackLayers",[]):
            spec=self.mesh.records[name]["value"];self.edits[name]=spec["opacity"]
            item=QListWidgetItem(name);item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if spec["enabled"] else Qt.CheckState.Unchecked);self.layers.addItem(item)
        self.layers.blockSignals(False);self.bake.setEnabled(bool(self.layers.count()) or layered);self.export.setEnabled(bool(self.layers.count()) or "printRecipe" in v or "timberRecipe" in v or "sampleRecipe" in v)
        self.bake.setText("编辑分层并烘焙" if layered else "应用并重烘焙")
        self.print_review.setEnabled("printRecipe" in v)
        if self.layers.count():self.layers.setCurrentRow(0)
        else:self.layer_changed(None)
        self.update_image()

    def layer_changed(self,current,*_):
        if current:
            self.strength.blockSignals(True);self.strength.setValue(self.edits[current.text()]*100);self.strength.blockSignals(False)
        spec=self.spec(current.text()) if current else {}
        self.grains.setVisible(spec.get("sediment")=="grains")
        self.grains.blockSignals(True);self.grains.setCurrentIndex(self.grains.findData(spec.get("grainLayout","stratified")))
        self.grains.blockSignals(False)
        self.split.setEnabled(bool(spec.get("source") and spec.get("effect") in ("stain","mineral") and not spec.get("sediment")))
        self.wipe.setEnabled(bool(self.layers.count()))
        self.update_image()

    def spec(self,key):
        return self.drafts[key] if key in self.drafts else self.mesh.records[key]["value"]

    def change_grains(self,*_):
        item=self.layers.currentItem()
        if item and self.spec(item.text()).get("sediment")=="grains":
            self.drafts[item.text()]={**self.spec(item.text()),"grainLayout":self.grains.currentData()}

    def add_draft(self,key,value,index):
        self.drafts[key]=value;self.edits[key]=value["opacity"]
        item=QListWidgetItem(key);item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if value["enabled"] else Qt.CheckState.Unchecked);self.layers.insertItem(index,item)

    def split_selected(self):
        from .weathering import dried_deposit
        item=self.layers.currentItem()
        if not item:return
        key=item.text();order=[self.layers.item(i).text() for i in range(self.layers.count())]
        if any(self.spec(n).get("maskFrom")==key or key in self.spec(n).get("removes",{}) for n in order):
            self.info.setText("此层已被其他图层引用，请先调整依赖关系。");return
        rim,ok=QInputDialog.getDouble(self,"干燥沉积","边线宽度（毫米）",.65,.03,100,2)
        if not ok:return
        grain,ok=QInputDialog.getDouble(self,"干燥沉积","颗粒尺寸（毫米）",.38,.03,100,2)
        if not ok:return
        try:
            args={**self.spec(key),"opacity":self.edits[key],"enabled":item.checkState()==Qt.CheckState.Checked}
            pieces=dried_deposit(args,rim,grain)
            if any(key+"_"+p in self.mesh.records or key+"_"+p in self.drafts for p in pieces):raise ValueError("拆分图层名称已存在")
        except (TypeError,ValueError) as exc:self.info.setText(str(exc));return
        i=self.layers.currentRow();self.layers.blockSignals(True);self.layers.takeItem(i)
        for j,(phase,v) in enumerate(pieces.items()):self.add_draft(key+"_"+phase,v,i+j)
        self.layers.blockSignals(False);self.layers.setCurrentRow(i);self.layer_changed(self.layers.currentItem())

    def edit_wipe(self):
        from .cleaning_dialog import WipeEditor
        order=[self.layers.item(i).text() for i in range(self.layers.count())];item=self.layers.currentItem()
        k=item.text() if item else None;edit=k is not None and self.spec(k)["effect"]=="wipe"
        prefix=order[:order.index(k)] if edit else order
        options={n:self.spec(n) for n in prefix if self.spec(n)["effect"] in ("stain","oil","mineral")}
        if not options:self.info.setText("先选择或创建可清除的污渍、水垢或油膜层。");return
        targets=list(dict.fromkeys(t for spec in options.values() for t in spec["targets"]))
        targets+=sorted(n for n,r in self.mesh.records.items() if isinstance(r["value"],dict) and r["value"].get("kind")=="surface-region/1" and n not in targets)
        name=k if edit else "擦拭路径";i=2
        while not edit and (name in self.mesh.records or name in self.drafts):name=f"擦拭路径_{i}";i+=1
        initial={**self.spec(k),"opacity":self.edits[k]} if edit else None
        dialog=WipeEditor(self.mesh,options,targets,name,initial,self)
        if not dialog.exec():return
        name=dialog.name.text().strip()
        if not (edit and name==k) and (name in self.mesh.records or name in self.drafts):
            self.info.setText("记录名已被使用。");return
        v=dialog.result_spec
        if edit:
            idx=self.layers.row(item);v["enabled"]=item.checkState()==Qt.CheckState.Checked;self.layers.takeItem(idx)
        else:idx=len(order)
        self.add_draft(name,v,idx);self.layers.setCurrentRow(idx);self.layer_changed(self.layers.currentItem())

    def set_strength(self,n):
        item=self.layers.currentItem()
        if item:self.edits[item.text()]=n/100

    def move(self,step):
        idx=self.layers.currentRow();dst=idx+step
        if idx<0 or not 0<=dst<self.layers.count():return
        item=self.layers.takeItem(idx);self.layers.insertItem(dst,item);self.layers.setCurrentRow(dst)

    def update_image(self,*_):
        v=self.value();mode=self.modes.currentText();img=None;note=""
        if mode=="图源" and self.sources.currentItem():
            name,key=self.sources.currentItem().data(Qt.ItemDataRole.UserRole);src=self.mesh.records[name]["value"]
            img=Image.open(BytesIO(src["maps"][key]));note=f"{src['size'][0]} × {src['size'][1]} · {src['widthMm']:g} mm"
        elif v:
            if mode=="三维材质":img=render(self.mesh,v,[.75,.48,1],[0,1,0],360)
            elif mode=="当前层遮罩" and self.layers.currentItem():
                k=self.layers.currentItem().text();raw=v.get("layerMasks",{}).get(k)
                if raw:img=Image.open(BytesIO(raw))
                s=v.get("layerStats",{}).get(k)
                if s:
                    spec=self.spec(k)
                    label={"film":"薄膜","rim":"干燥边线","grains":"沉积颗粒"}.get(spec.get("sediment"),s["effect"])
                    note=f"{label} · 有效覆盖 {s['weightedCoverage']:.1%} · {s['areaMm2']:.1f} mm²"
                    if spec.get("removes"):note+="　清除对象："+"、".join(spec["removes"])
                    if s.get("removedAreaMm2"):note+=f"　擦除量 {s['removedAreaMm2']:.1f} mm²"
            elif mode in ("清漆强度","清漆粗糙度"):
                if "clearcoat" in v:img=Image.open(BytesIO(v["clearcoat"])).getchannel("R" if mode=="清漆强度" else "G")
            elif mode in ("粗糙度","金属度","环境遮蔽"):
                img=Image.open(BytesIO(v["metalRough"])).getchannel({"粗糙度":"G","金属度":"B","环境遮蔽":"R"}[mode])
            else:
                key={"底色":"albedo","法线":"normal","附加高度":"relief","合成总高度":"totalRelief","总损耗":"wearMask"}.get(mode)
                if key and key in v:
                    img=Image.open(BytesIO(v[key]))
                    if key in ("relief","totalRelief"):
                        import numpy as np
                        img=Image.fromarray((np.asarray(img,dtype=np.uint16)>>8).astype("u1"));note=f"毫米范围 {v[key+'RangeMm']}"
        self.image.clear()
        if img is not None:
            img.thumbnail((490,365),Image.Resampling.LANCZOS);rgb=img.convert("RGB")
            data=rgb.tobytes();q=QImage(data,rgb.width,rgb.height,rgb.width*3,QImage.Format.Format_RGB888).copy()
            self.image.setPixmap(QPixmap.fromImage(q))
        else:self.image.setText("当前材质没有此图像")
        self.info.setText(note or (f"{v['size']}²　{v.get('application','')}" if v else ""))

    def choose(self,cmd):
        if cmd=="close":self.reject();return
        if cmd=="bake" and self.value().get("application")=="base" and "pbrLayers" in self.value().get("timberRecipe",{}):cmd="timber"
        if cmd=="agent" and not self.brief.toPlainText().strip():
            self.brief.setFocus();return
        self.action=cmd;self.accept()

    def edited_layers(self):
        return [(self.layers.item(i).text(),self.edits[self.layers.item(i).text()],
                 self.layers.item(i).checkState()==Qt.CheckState.Checked) for i in range(self.layers.count())]
