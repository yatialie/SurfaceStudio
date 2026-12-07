"""Desktop editor for reusable bitmap decal materials, ordered placement and PBR baking."""
import copy
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt,QTimer
from PySide6.QtWidgets import (QComboBox,QDialog,QDialogButtonBox,QDoubleSpinBox,QFileDialog,QFormLayout,
    QHBoxLayout,QInputDialog,QLabel,QLineEdit,QListWidget,QListWidgetItem,QMessageBox,QSpinBox,
    QTableWidget,QTableWidgetItem,QTabWidget,QVBoxLayout,QWidget)

from . import asset
from .model import require
from .overlay import FILES,bitmap_layer,dimensions,folder_source,load_package,save_package
from .overlay_art import LABELS,STYLES,generate
from .overlay_cli import bake_records,unpack_source
from .prop_geometry import millimetres
from .sample_ui import button,combo,number,pixmap,row


def comma(v):
    return ", ".join(format(float(x),".12g") for x in v)


class PlacementDialog(QDialog):
    def __init__(self,parent,source,initial=None):
        super().__init__(parent);self.host=parent;self.records=parent.records
        self.setWindowTitle("毫米定位与图层混合");self.resize(900,475)
        key,v=initial if initial else ("",{})
        root=QVBoxLayout(self);form=QFormLayout();root.addLayout(form)
        self.name=QLineEdit(key or parent.unique(source+" · 图层"))
        self.source=QComboBox();self.source.addItems(parent.source_names());self.source.setCurrentText(source)
        self.target=QComboBox();self.target.addItem("整个物体",["*"])
        for n,r in self.records.items():
            if isinstance(r["value"],dict) and r["value"].get("kind")=="surface-region/1":self.target.addItem(n,[n])
        targets=v.get("targets",[parent.selection] if parent.selection else ["*"])
        match=next((i for i in range(self.target.count()) if self.target.itemData(i)==targets),-1)
        if match<0:self.target.addItem("、".join(targets),targets);match=self.target.count()-1
        self.target.setCurrentIndex(match)
        self.opacity=number(0.,1.,v.get("opacity",1.),3)
        self.gain=number(0.,8.,v.get("heightGain",1.),3)
        self.blend=combo({"normal":"正常覆盖","multiply":"正片叠底（保留底纹）"})
        self.blend.setCurrentIndex(max(0,self.blend.findData(v.get("blend","normal"))))
        form.addRow("图层名",self.name);form.addRow("图源与作用表面",row(self.source,self.target))
        form.addRow("混合",row(self.blend,QLabel("不透明度"),self.opacity,QLabel("高度倍率"),self.gain))
        self.table=QTableWidget(0,5);self.table.setHorizontalHeaderLabels(
            ["中心 XYZ（mm）","横向 U","向图像下方 V","覆盖宽、高（mm）","投射厚度（mm）"])
        self.table.setColumnWidth(0,212);self.table.setColumnWidth(3,148);root.addWidget(self.table,1)
        if v:
            for p in v["projectors"]:self.append(p)
        else:
            pick=getattr(parent.studio,"last_pick",None)
            candidate=pick and "face" in pick and (targets==["*"] or
                any(pick["face"] in self.records[k]["value"]["faces"] for k in targets))
            self.add_plane("pick" if candidate else "top")
        tools=QHBoxLayout();root.addLayout(tools)
        for title,op in (("添加水平投射","top"),("添加前立面投射","front"),("添加侧面投射","side"),("按已拾取表面添加","pick")):
            tools.addWidget(button(title,lambda mode=op:self.guarded_plane(mode)))
        tools.addWidget(button("移除所选投射",lambda:self.table.removeRow(self.table.currentRow()) if self.table.currentRow()>=0 else None))
        self.message=QLabel("同一张素材可添加多次投射，跨棱时可分别指定两面的坐标。");root.addWidget(self.message)
        actions=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        actions.accepted.connect(self.check);actions.rejected.connect(self.reject);root.addWidget(actions)
        self.enabled=v.get("enabled",True)

    def append(self,p):
        i=self.table.rowCount();self.table.insertRow(i)
        size=dimensions(self.records[self.source.currentText()]["value"])
        for j,txt in enumerate((comma(p["originMm"]),comma(p["uAxis"]),comma(p["vAxis"]),comma(p.get("sizeMm",size)),str(p.get("depthMm",4.)))):
            self.table.setItem(i,j,QTableWidgetItem(txt))

    def guarded_plane(self,mode):
        try:self.add_plane(mode)
        except (ValueError,KeyError) as exc:self.message.setText(str(exc))

    def add_plane(self,mode):
        m=self.host.mesh;sc=millimetres(m);targets=self.target.currentData()
        ids=np.arange(len(m.triangles)) if targets==["*"] else np.unique(np.concatenate([self.records[k]["value"]["faces"] for k in targets]))
        p=m.xyz[m.triangles[ids]]*sc
        axes={"top":([1,0,0],[0,0,1]),"front":([1,0,0],[0,-1,0]),"side":([0,0,-1],[0,-1,0])}
        if mode=="pick":
            pick=getattr(self.host.studio,"last_pick",None)
            require(pick and "face" in pick and pick["face"] in ids,"先在所选作用表面点选一个面，再打开本面板")
            tri=m.xyz[m.triangles[pick["face"]]];n=np.cross(tri[1]-tri[0],tri[2]-tri[0])
            require(np.linalg.norm(n)>1e-12,"选中面面积为零");n/=np.linalg.norm(n)
            u=np.array([1.,0,0]) if abs(n[0])<.9 else np.array([0.,0,1]);u-=n*(u@n);u/=np.linalg.norm(u)
            v=np.cross(u,n);center=np.asarray(pick["xyz"])*sc
        else:
            u,v=map(np.asarray,axes[mode]);n=np.cross(v,u)
            center=(p.min((0,1))+p.max((0,1)))*.5
            center+=n*((p@n).max()-center@n)
        self.append({"originMm":center,"uAxis":u,"vAxis":v})

    def check(self):
        try:
            name=self.name.text().strip();require(name,"请输入图层名")
            frames=[]
            for i in range(self.table.rowCount()):
                def vec(j):return [float(x) for x in self.table.item(i,j).text().replace("，",",").split(",")]
                frames.append(dict(originMm=vec(0),uAxis=vec(1),vAxis=vec(2),sizeMm=vec(3),
                                   depthMm=float(self.table.item(i,4).text())))
            spec=bitmap_layer(self.target.currentData(),self.source.currentText(),frames,opacity=self.opacity.value(),
                              blend=self.blend.currentData(),height_gain=self.gain.value(),enabled=self.enabled)
            self.result_layer=(name,spec)
        except (ValueError,KeyError) as exc:self.message.setText(str(exc));return
        self.accept()


class OverlayDialog(QDialog):
    def __init__(self,studio):
        super().__init__(studio);self.studio=studio;self.mesh=studio.mesh
        self.records=dict(self.mesh.records);self.pending={};self.selection=None;self.future=None
        self.setWindowTitle("独立贴图叠加与 PBR 烘焙");self.resize(1010,665)
        sel=studio.selection
        if sel is not None and not sel.whole:
            self.selection=self.unique("旧化选区")
            self.pending[self.selection]={"source":"viewport selection","value":{"kind":"surface-region/1","faces":np.array(sel.faces,dtype="<u4"),"exportNode":False}}
            self.records.update(self.pending)
        root=QVBoxLayout(self);self.status=QLabel();self.status.setWordWrap(True)
        self.tabs=QTabWidget();root.addWidget(self.tabs,1);root.addWidget(self.status)
        self.art_tab();self.stack_tab()
        self.timer=QTimer(self);self.timer.setInterval(80);self.timer.timeout.connect(self.poll)
        self.refresh_sources()
        selected=self.records.get(studio.paint_name,{}).get("value",{})
        if selected.get("application")=="weathered":
            self.base.setCurrentText(selected["basePaint"]);self.output.setText(studio.paint_name)
            self.ao=selected.get("aoSettings",{}).copy()
            for key in selected["stackLayers"]:self.entries.append((key,copy.deepcopy(self.records[key]["value"])))
            self.tabs.setCurrentIndex(1)
        else:self.base.setCurrentText(studio.paint_name or "")
        self.refresh_layers()
        self.status.setText("选择或生成一套贴图，再将它放到模型表面。")

    def unique(self,base):
        names=set(self.records)|{n for n,_ in getattr(self,"entries",[])}
        name=base;i=2
        while name in names:name=f"{base} {i}";i+=1
        return name

    def act(self,title,func):
        def go():
            try:func()
            except (ValueError,KeyError,OSError,RuntimeError) as exc:self.status.setText(str(exc))
        return button(title,go)

    def tab(self,title):
        widget=QWidget();self.tabs.addTab(widget,title);return QVBoxLayout(widget)

    def art_tab(self):
        body=self.tab("贴图素材")
        self.kind=combo(LABELS);self.art_name=QLineEdit("划痕素材")
        self.width=number(.1,10000,100.,2);self.height=number(.1,10000,65.,2)
        self.depth=number(-8,8,STYLES["scratch"][2],3)
        self.pixels=QSpinBox();self.pixels.setRange(64,4096);self.pixels.setValue(768)
        self.seed=QSpinBox();self.seed.setRange(0,2**31-1);self.seed.setValue(7)
        self.letters=QLineEdit("林 97")
        form=QFormLayout();body.addLayout(form)
        form.addRow("生成痕迹",row(self.kind,self.art_name));form.addRow("覆盖宽 × 高（mm）",row(self.width,self.height,QLabel("长边 px"),self.pixels))
        form.addRow("物理起伏（mm）",row(self.depth,QLabel("种子"),self.seed,QLabel("刻字内容"),self.letters))
        def kind_changed():
            k=self.kind.currentData();self.art_name.setText(self.unique(LABELS[k]+"素材"));self.depth.setValue(STYLES[k][2])
            self.letters.setEnabled(k=="engraving")
        self.kind.currentIndexChanged.connect(kind_changed);self.letters.setEnabled(False)
        body.addWidget(row(self.act("生成多通道贴图",self.generate),self.act("导入素材包",self.import_package),
                           self.act("导入 PNG 贴图组",self.import_folder)))
        self.src=QComboBox();self.channel=QComboBox()
        self.src.currentIndexChanged.connect(self.channels);self.channel.currentIndexChanged.connect(self.preview)
        body.addWidget(row(QLabel("工程中的图源"),self.src,self.channel))
        self.image=QLabel();self.image.setMinimumHeight(170);self.image.setAlignment(Qt.AlignmentFlag.AlignCenter);body.addWidget(self.image,1)
        body.addWidget(row(self.act("用此素材添加图层",self.add_layer),self.act("替换通道并另存素材",self.replace_channel),
                           self.act("导出素材包",self.export_package),self.act("导出独立 PNG",self.export_png)))

    def stack_tab(self):
        body=self.tab("图层与烘焙");self.entries=[];self.ao={}
        self.base=QComboBox();self.base.addItem("新建中性底材（默认二级精度）","")
        for k,r in self.records.items():
            v=r["value"]
            if asset.is_paint(v) and v["kind"].startswith("prop-paint") and v.get("application")!="weathered":self.base.addItem(k,k)
        self.output=QLineEdit(self.unique("旧化成品"));body.addWidget(row(QLabel("干净底材"),self.base,QLabel("输出材质"),self.output))
        self.list=QListWidget();self.list.itemChanged.connect(self.checked)
        self.list.currentRowChanged.connect(self.row_changed)
        self.list.itemDoubleClicked.connect(lambda *_:self.act_edit())
        body.addWidget(QLabel("图层从底到顶依次合成"));body.addWidget(self.list,1)
        self.strength=number(0.,1.,1.,3);self.strength.valueChanged.connect(self.opacity)
        body.addWidget(row(QLabel("所选图层不透明度"),self.strength,self.act("编辑投射与贴图",self.edit_layer),
                           self.act("上移",lambda:self.move(-1)),self.act("下移",lambda:self.move(1)),self.act("移除图层",self.remove)))
        body.addWidget(self.act("烘焙底色、粗糙度、总高度与法线",self.bake))

    def source_names(self):
        return [k for k,r in self.records.items() if isinstance(r["value"],dict) and r["value"].get("kind")=="texture-source/1"]

    def refresh_sources(self,name=None):
        self.src.blockSignals(True);self.src.clear();self.src.addItems(self.source_names())
        if name:self.src.setCurrentText(name)
        self.src.blockSignals(False);self.channels()

    def channels(self,*_):
        v=self.records.get(self.src.currentText(),{}).get("value",{})
        self.channel.blockSignals(True);self.channel.clear()
        for k in FILES:
            if k in v.get("maps",{}):self.channel.addItem(FILES[k],k)
        self.channel.blockSignals(False);self.preview()

    def preview(self,*_):
        k=self.channel.currentData();self.image.clear()
        if not k:return
        v=self.records[self.src.currentText()]["value"]
        with Image.open(BytesIO(v["maps"][k])) as im:
            if im.mode.startswith("I"):im=Image.fromarray((np.asarray(im,dtype=np.uint16)>>8).astype("u1"))
            im.thumbnail((585,242),Image.Resampling.LANCZOS)
            if im.mode=="RGBA":
                y,x=np.indices((im.height,im.width));bg=np.uint8(104+22*((x//12+y//12)%2))
                back=Image.fromarray(bg).convert("RGBA");back.alpha_composite(im);im=back
            self.image.setPixmap(pixmap(im.convert("RGB")))

    def collect(self,name,source):
        require(name and name not in self.records,"请使用新的素材名称")
        self.pending[name]={"source":"reusable PBR overlay","value":source};self.records.update(self.pending)
        self.mesh.records={**self.mesh.records,name:self.pending[name]};self.studio.dirty=True
        self.studio.agent_panel.reset();self.studio.refresh_records()
        self.refresh_sources(name);self.status.setText(f"已将 {len(source['maps'])} 个 PNG 通道登记到工程，可保存资产或独立素材包。")

    def generate(self):
        name=self.art_name.text().strip();require(name and name not in self.records,"请使用新的素材名称")
        args=(self.kind.currentData(),self.width.value(),self.height.value(),self.pixels.value(),self.seed.value(),self.letters.text())
        depth=self.depth.value()
        self.run("正在生成独立的 PBR 贴图…",lambda:generate(*args,depth_mm=depth),lambda s:self.collect(name,s))

    def import_package(self):
        f,_=QFileDialog.getOpenFileName(self,"导入贴图素材包","","PBR 素材 (*.surfoverlay)")
        if f:self.collect(self.unique(Path(f).stem),load_package(f))

    def import_folder(self):
        f=QFileDialog.getExistingDirectory(self,"选择含 BaseColor、Opacity、Roughness、Height16 等 PNG 的目录")
        if not f:return
        width,ok=QInputDialog.getDouble(self,"实物尺寸","整幅图片宽度（mm）",self.width.value(),.1,10000,3)
        if not ok:return
        span=None
        if (Path(f)/FILES["height"]).is_file():
            lo,ok=QInputDialog.getDouble(self,"高度标定","黑色对应（mm）",-.5,-8,0,4)
            if not ok:return
            hi,ok=QInputDialog.getDouble(self,"高度标定","白色对应（mm）",0.,0,8,4)
            if not ok:return
            span=[lo,hi]
        self.collect(self.unique(Path(f).name),folder_source(f,width,span))

    def current_source(self):
        name=self.src.currentText();require(name,"请先生成或导入一套贴图");return self.records[name]["value"]

    def export_package(self):
        src=self.current_source()
        f,_=QFileDialog.getSaveFileName(self,"保存独立素材包",self.src.currentText()+".surfoverlay","素材包 (*.surfoverlay)")
        if f:save_package(src,f);self.status.setText("已导出可跨模型复用的贴图素材包。")

    def export_png(self):
        src=self.current_source();f=QFileDialog.getExistingDirectory(self,"选择独立贴图的空目录")
        if f:unpack_source(src,f);self.status.setText("已导出源 PNG 与毫米标定。")

    def replace_channel(self):
        from .texture_source import build_source,import_image
        src=self.current_source();channel=self.channel.currentData()
        path,_=QFileDialog.getOpenFileName(self,"选择与当前素材对齐的通道图","","图像 (*.png *.tif *.tiff *.jpg *.jpeg)")
        if path:
            name=self.unique(self.src.currentText()+" 修改")
            maps={**src["maps"],channel:import_image(path)}
            self.collect(name,build_source(maps,src["widthMm"],src["provenance"],src["coverageFrom"]))

    def refresh_layers(self,select=None):
        self.list.blockSignals(True);self.list.clear()
        for name,v in self.entries:
            item=QListWidgetItem(name);item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if v["enabled"] else Qt.CheckState.Unchecked);self.list.addItem(item)
        self.list.blockSignals(False)
        if self.entries:self.list.setCurrentRow(min(select if select is not None else 0,len(self.entries)-1))

    def checked(self,item):
        i=self.list.row(item)
        if i>=0:self.entries[i][1]["enabled"]=item.checkState()==Qt.CheckState.Checked

    def row_changed(self,i):
        self.strength.blockSignals(True)
        if 0<=i<len(self.entries):self.strength.setValue(self.entries[i][1]["opacity"])
        self.strength.blockSignals(False)

    def opacity(self,v):
        i=self.list.currentRow()
        if 0<=i<len(self.entries):self.entries[i][1]["opacity"]=v

    def add_layer(self):
        self.current_source();d=PlacementDialog(self,self.src.currentText())
        if d.exec():
            name,v=d.result_layer
            require(name not in {k for k,_ in self.entries} and name not in self.records,"请使用新的图层名")
            self.entries.append((name,v));self.refresh_layers(len(self.entries)-1);self.tabs.setCurrentIndex(1)

    def act_edit(self):
        try:self.edit_layer()
        except (ValueError,KeyError) as exc:self.status.setText(str(exc))

    def edit_layer(self):
        i=self.list.currentRow();require(i>=0,"请选择一个贴图层")
        name,v=self.entries[i];require(v["effect"]=="bitmap","此层可调强度与顺序；其几何参数可在材质工作台编辑")
        d=PlacementDialog(self,v["source"],(name,v))
        if d.exec():
            new,spec=d.result_layer
            require(new==name or (new not in {k for k,_ in self.entries} and new not in self.records),"图层名已被使用")
            self.entries[i]=(new,spec);self.refresh_layers(i)

    def move(self,step):
        i=self.list.currentRow();j=i+step
        if i>=0 and 0<=j<len(self.entries):self.entries.insert(j,self.entries.pop(i));self.refresh_layers(j)

    def remove(self):
        i=self.list.currentRow()
        if i>=0:self.entries.pop(i);self.refresh_layers(i)

    def bake(self):
        from dataclasses import replace
        require(self.entries,"先添加至少一层贴图")
        name=self.output.text().strip();base=self.base.currentData() or None;rows=copy.deepcopy(self.entries)
        draft=replace(self.mesh,records=self.mesh.records.copy())
        def done(result):
            self.mesh.records=draft.records;self.mesh.meta=dict(self.mesh.meta,previewPaint=name)
            self.studio.dirty=True;self.studio.agent_panel.reset();self.studio.refresh_records()
            self.studio.show_record(name);self.records=dict(draft.records)
            self.entries=[(k,copy.deepcopy(self.records[k]["value"])) for k in self.records[name]["value"]["stackLayers"]]
            self.refresh_layers()
            self.status.setText(f"已烘焙 {result['size']} × {result['size']} 成品，可保存工程或导出贴图。")
        self.run("正在从干净底材按顺序合成贴图并重算法线…",
                 lambda:bake_records(draft,name,base,rows,self.pending,self.ao),done)

    def run(self,label,fn,done):
        require(self.future is None,"请等待当前操作完成")
        self.status.setText(label);self.tabs.setEnabled(False);self.done_work=done;self.future=self.studio.pool.submit(fn);self.timer.start()

    def poll(self):
        if self.future is None or not self.future.done():return
        f,self.future=self.future,None;self.timer.stop();self.tabs.setEnabled(True)
        try:self.done_work(f.result())
        except Exception as e:self.status.setText(str(e))

    def reject(self):
        if self.future is None:super().reject()

    def closeEvent(self,event):
        if self.future is None:super().closeEvent(event)
        else:event.ignore()
