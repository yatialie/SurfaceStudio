"""Desktop editor for registered material samples, physical bindings and engine reviews."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox,QColorDialog,QComboBox,QDialog,QDialogButtonBox,QDoubleSpinBox,
    QFileDialog,QFormLayout,QGridLayout,QHBoxLayout,QInputDialog,QLabel,QLineEdit,QListWidget,QPushButton,
    QSpinBox,QTabWidget,QVBoxLayout,QWidget)

from . import asset
from .agent import name_of
from .comparison_ui import ImagePane
from .material import png
from .material_sample import CHANNELS, FULL, KIND, PRESETS, RANGES, create, image_from, load_package, save_package, tune
from .model import require
from .sample_agent import selected
from .sample_review import compare_capture, review
from .unreal_review import configure, connection, unreal_review


PRESET_LABELS = {"plaster":"抹灰墙面","painted_wall":"涂漆墙裙","varnished_wood":"清漆木材","painted_metal":"喷漆金属",
                 "terrazzo":"水磨石","chalkboard":"黑板","custom":"自定义"}
ZONE_LABELS = {"corners":"四角取样","wear":"磨损／露底","shadow":"去除阴影","highlight":"去除反光","protect":"保护标记","intact":"完好表面"}
COLORS = {"corners":"#6dddc3","wear":"#f5a247","shadow":"#478cdd","highlight":"#e67db5","protect":"#44bd91","intact":"#dfdfdf"}
PARAM_LABELS = {"roughness":"完好面粗糙度","wear_roughness":"磨损面粗糙度","metallic":"完好面金属度","wear_metallic":"磨损面金属度",
                "detail_mm":"纹理起伏 mm","wear_depth_mm":"掉漆深度 mm","delight":"去光强度","wear_amount":"磨损强度","tint_amount":"调色强度"}
FILTER = "图像 (*.png *.jpg *.jpeg *.tif *.tiff *.webp *.bmp)"


def pixmap(pic):
    im = pic.convert("RGB")
    return QPixmap.fromImage(QImage(im.tobytes(), im.width, im.height, im.width*3, QImage.Format.Format_RGB888).copy())


def button(text, action):
    item = QPushButton(text)
    item.clicked.connect(lambda:action())
    return item


def combo(options):
    box = QComboBox()
    for data, text in options.items():
        box.addItem(text,data)
    return box


def number(low, high, value, decimals=2):
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(low,high)
    box.setValue(value)
    box.setSingleStep(.05 if high<=8 else 10.)
    return box


def row(*widgets):
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0,0,0,0)
    for child in widgets:
        layout.addWidget(child)
    return widget


class PhotoCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(310,230)
        self.picture = QPixmap()
        self.quad = [p.copy() for p in FULL]
        self.zones, self.active = [], []
        self.mode = "corners"
        self.is_default = True

    def load(self, im):
        self.picture = pixmap(im)
        self.zones,self.active = [],[]
        self.full()

    def full(self):
        self.quad = [p.copy() for p in FULL]
        self.is_default = True
        self.update()

    def bounds(self):
        if self.picture.isNull():
            return QRectF()
        size = self.picture.size().scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((self.width()-size.width())/2,(self.height()-size.height())/2,size.width(),size.height())

    def paintEvent(self,event):
        painter = QPainter(self)
        painter.fillRect(self.rect(),QColor("#20292d"))
        rect = self.bounds()
        if rect.isEmpty():
            painter.setPen(QColor("#b8c7c8"))
            painter.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"打开参考照片后点选四个角")
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(rect,self.picture,QRectF(self.picture.rect()))
        layers = [("corners",self.quad,len(self.quad)==4)]
        layers.extend((s["role"],s["points"],True) for s in self.zones)
        layers.append((self.mode,self.active,False))
        for role,points,closed in layers:
            vertices=[QPointF(rect.x()+x*rect.width(),rect.y()+y*rect.height()) for x,y in points]
            color=QColor(COLORS[role]);painter.setPen(QPen(color,2))
            if closed and len(points)>=3:
                color.setAlpha(15 if role=="corners" else 85)
                painter.setBrush(color);painter.drawPolygon(vertices)
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                for a,b in zip(vertices,vertices[1:]):
                    painter.drawLine(a,b)
            for i,p in enumerate(vertices):
                painter.drawEllipse(p,3,3)
                if role=="corners" and not self.is_default:
                    painter.drawText(p+QPointF(4,-4),str(i+1))

    def mousePressEvent(self,event):
        rect = self.bounds()
        pt = event.position()
        if rect.isEmpty() or not rect.contains(pt):
            return
        if event.button()==Qt.MouseButton.RightButton:
            self.finish_zone()
            return
        if event.button()!=Qt.MouseButton.LeftButton:
            return
        point=[(pt.x()-rect.x())/rect.width(),(pt.y()-rect.y())/rect.height()]
        if self.mode=="corners":
            if self.is_default or len(self.quad)==4:
                self.quad=[]
            self.is_default=False
            self.quad.append(point)
        else:
            self.active.append(point)
        self.update()

    def finish_zone(self):
        if self.mode!="corners" and len(self.active)>=3:
            self.zones.append({"role":self.mode,"points":self.active})
            self.active=[]
            self.update()

    def undo(self):
        if self.active:
            self.active.pop()
        elif self.mode=="corners" and self.quad:
            self.quad.pop()
            self.is_default=False
        elif self.zones:
            self.zones.pop()
        self.update()


class SampleDialog(QDialog):
    def __init__(self, studio):
        super().__init__(studio)
        self.studio = studio
        self.setWindowTitle("表面工坊 · 材质样本")
        self.resize(1060,735)
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="surface-samples")
        self.future=None
        self.raw=self.last_report=self.review_image=None
        self.aligned={}
        self.bindings=[]
        self.tabs=QTabWidget()
        self.status=QLabel("选择参考图，或打开已有材质样本。")
        self.status.setWordWrap(True)
        root=QVBoxLayout(self)
        self.library=QComboBox()
        self.library.currentIndexChanged.connect(self.sync)
        root.addWidget(row(QLabel("当前材质样本"),self.library,self.action("导入样本",self.import_sample),
                           self.action("导出样本",self.export_sample)))
        root.addWidget(self.tabs,1)
        root.addWidget(self.status)
        self.canvas=PhotoCanvas()
        self.create_tab()
        self.edit_tab()
        self.apply_tab()
        self.review_tab()
        self.timer=QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.poll)
        self.reload()

    def guarded(self,fn):
        try:
            return fn()
        except Exception as exc:
            self.status.setText(str(exc))

    def action(self,text,fn):
        return button(text,lambda:self.guarded(fn))

    def task(self,note,work,done):
        require(self.future is None,"请等待当前任务完成")
        self.tabs.setEnabled(False)
        self.status.setText(note)
        self.done_work=done
        self.future=self.worker.submit(work)
        self.timer.start()

    def poll(self):
        if self.future is None or not self.future.done():
            return
        future,self.future=self.future,None
        self.timer.stop()
        self.tabs.setEnabled(True)
        self.guarded(lambda:self.done_work(future.result()))

    def reject(self):
        if self.future is None:
            super().reject()

    def closeEvent(self,event):
        if self.future is not None:
            event.ignore()
        else:
            super().closeEvent(event)

    def done(self,result):
        if self.future is not None:
            return
        self.worker.shutdown(wait=False)
        super().done(result)

    def tab(self,title):
        tab=QWidget(); layout=QVBoxLayout(tab)
        self.tabs.addTab(tab,title)
        return layout

    def create_tab(self):
        layout=self.tab("参考取样")
        self.source_label=QLabel("支持照片或已校正的材质图")
        self.mode=combo(ZONE_LABELS)
        self.mode.currentIndexChanged.connect(self.set_mode)
        layout.addWidget(row(self.action("打开参考照片",self.open_photo),self.source_label,self.mode,
                             self.action("整张图",self.canvas.full),self.action("撤销一点",self.canvas.undo),
                             self.action("完成区域",self.canvas.finish_zone)))
        layout.addWidget(self.canvas,1)
        layout.addWidget(QLabel("四角按左上、右上、右下、左下依次点选。标记磨损、阴影或反光后点「完成区域」。"))
        self.sample_name=QLineEdit("MaterialSample")
        self.width_mm=number(.1,100000,600)
        self.height_mm=number(.1,100000,400)
        self.sample_limit=combo({512:"512 px",1024:"1024 px",2048:"2048 px"})
        self.sample_limit.setCurrentIndex(2)
        self.preset=combo(PRESET_LABELS)
        self.evidence=combo({"scene":"场景参考","closeup":"近景照片","scan":"实测扫描","inferred":"同类材质推定"})
        form=QFormLayout()
        form.addRow("样本名称",self.sample_name)
        form.addRow("校正后长边上限",self.sample_limit)
        form.addRow("实物尺寸 mm",row(QLabel("宽"),self.width_mm,QLabel("高"),self.height_mm,self.preset,self.evidence))
        layout.addLayout(form)
        self.maps_label=QLabel("可添加与原图对齐的 PBR 通道")
        layout.addWidget(row(self.action("补充通道",self.add_channel),self.maps_label,self.action("建立样本",self.register_sample)))

    def set_mode(self):
        self.canvas.finish_zone()
        self.canvas.active=[]
        self.canvas.mode=self.mode.currentData()
        self.canvas.update()

    def open_photo(self):
        file,_=QFileDialog.getOpenFileName(self,"选择材质参考图","",FILTER)
        if file:
            self.load_photo(Path(file))

    def load_photo(self,path):
        raw=Path(path).read_bytes()
        photo=image_from(raw)
        self.raw=raw
        self.aligned={}
        self.maps_label.setText("可添加与原图对齐的 PBR 通道")
        self.canvas.load(photo)
        self.mode.setCurrentIndex(0)
        self.source_label.setText(Path(path).name)
        self.sample_name.setText(Path(path).stem[:60])

    def add_channel(self):
        require(self.raw is not None,"先打开参考照片")
        role,ok=QInputDialog.getItem(self,"补充通道","通道（法线使用 OpenGL 格式）",list(CHANNELS),0,False)
        if not ok:return
        file,_=QFileDialog.getOpenFileName(self,"选择与参考照片对齐的通道","",FILTER)
        if file:
            raw=Path(file).read_bytes()
            require(image_from(raw).size==self.canvas.picture.size().toTuple(),"通道与照片尺寸不同")
            self.aligned[role]=raw
            self.maps_label.setText("已添加 "+"、".join(self.aligned))

    def register_sample(self):
        require(self.raw is not None,"先选择参考照片")
        require(not self.canvas.active or len(self.canvas.active)>=3,"未完成的标记至少需要三个点")
        self.canvas.finish_zone()
        name=name_of(self.sample_name.text().strip())
        require(name not in self.studio.mesh.records,"名称已经使用，请选择新的样本名")
        args=(self.raw,self.canvas.quad,[self.width_mm.value(),self.height_mm.value()],self.preset.currentData())
        kw=dict(zones=self.canvas.zones,maps=self.aligned,evidence=self.evidence.currentData(),description=self.source_label.text(),
                max_size=self.sample_limit.currentData())
        def done(value):
            if self.store(name,value):
                self.tabs.setCurrentIndex(1)
        self.task("正在校正透视并登记样本…",lambda:create(*args,**kw),done)

    def edit_tab(self):
        layout=self.tab("样本与参数")
        self.description=QLabel()
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        self.physical_width=number(.1,100000,100.,3)
        self.physical_height=number(.1,100000,100.,3)
        layout.addWidget(row(QLabel("实物覆盖宽 × 高（mm）"),self.physical_width,self.physical_height))
        grid=QGridLayout()
        self.controls={}
        for i,(key,(low,high)) in enumerate(RANGES.items()):
            self.controls[key]=number(low,high,low,3)
            y,x=divmod(i,3)
            grid.addWidget(QLabel(PARAM_LABELS[key]),y,x*2)
            grid.addWidget(self.controls[key],y,x*2+1)
        self.tint=self.action("底色",self.choose_color)
        grid.addWidget(self.tint,3,0)
        layout.addLayout(grid)
        self.flat=ImagePane(); self.flat.setMinimumHeight(190)
        layout.addWidget(self.flat,1)
        layout.addWidget(row(self.action("查看原图／标记",self.show_source),self.action("预览底色和通道",self.show_maps),
                             self.action("保存参数",self.save_params)))

    def current(self):
        name=self.library.currentText()
        require(name and name in self.studio.mesh.records,"先建立或导入材质样本")
        return name,self.studio.mesh.records[name]["value"]

    def draft(self):
        name, sample=self.current()
        params={k:c.value() for k,c in self.controls.items()}
        params["tint"]=self.tint_value
        size=[self.physical_width.value(),self.physical_height.value()]
        return name,sample if params==sample["params"] and size==sample["sizeMm"] else tune(sample,params,size_mm=size)

    def choose_color(self):
        color=QColorDialog.getColor(QColor(self.tint_value),self)
        if color.isValid():
            self.tint_value=color.name()
            self.tint.setText("底色 "+self.tint_value)

    def show_source(self):
        from .sample_review import source_panels,contact_sheet
        _,s=self.current()
        _,_,(_,panels)=source_panels(s)
        self.flat.set_image(pixmap(contact_sheet([(k,[("",p)]) for k,p in panels],240,160)))

    def show_maps(self):
        from .material_sample import channels,map_images
        from .sample_review import contact_sheet
        _,s=self.draft()
        def work():
            clean,worn=channels(s)
            full=map_images(worn)
            return contact_sheet([("完好底色",[("",map_images(clean)["albedo"])]),
                                  ("含磨损底色",[("",full["albedo"])]),("粗糙度",[("",full["metalRough"].getchannel("G"))]),
                                  ("法线",[("",full["normal"])])],205,145)
        self.task("正在计算底色和表面通道…",work,lambda img:self.flat.set_image(pixmap(img)))

    def save_params(self):
        name,sample=self.draft()
        self.store(name,sample)

    def import_sample(self):
        from .studio import EXAMPLES
        file,_=QFileDialog.getOpenFileName(self,"导入独立材质样本",str(EXAMPLES/"material-samples"),"材质样本 (*.surfsample)")
        if not file:return
        name,ok=QInputDialog.getText(self,"导入材质样本","工程中的名称",text=Path(file).stem)
        if not ok:return
        name=name_of(name.strip())
        require(name not in self.studio.mesh.records,"名称已经使用")
        self.store(name,load_package(file))

    def export_sample(self):
        name,sample=self.draft()
        file,_=QFileDialog.getSaveFileName(self,"导出可复用样本",name+".surfsample","材质样本 (*.surfsample)")
        if file:
            save_package(sample,file); self.status.setText("已导出 "+file)

    def store(self,name,value):
        mesh=self.studio.mesh
        mesh.records={**mesh.records,name:{"source":"material sample workbench","value":value}}
        self.studio.dirty=True
        self.studio.agent_panel.reset()
        self.studio.refresh_records()
        self.reload(name)
        self.status.setText("样本已写入当前工程，可使用「保存资产」保存。")
        return True

    def reload(self,selected_name=None):
        records=self.studio.mesh.records
        name=selected_name or self.library.currentText()
        self.library.blockSignals(True);self.library.clear()
        self.library.addItems([k for k,r in records.items() if isinstance(r["value"],dict) and r["value"].get("kind")==KIND])
        self.library.setCurrentText(name);self.library.blockSignals(False)
        for box,default,names in ((self.target,"*",[k for k,r in records.items() if isinstance(r["value"],dict) and r["value"].get("kind")=="surface-region/1"]),
                                  (self.base,"",[k for k,r in records.items() if asset.is_paint(r["value"]) and r["value"]["kind"].startswith("prop-paint/")])):
            current=box.currentData()
            box.clear();box.addItem("全部表面" if default=="*" else "新建中性基底",default)
            for k in names:box.addItem(k,k)
            index=box.findData(current)
            if index>=0:box.setCurrentIndex(index)
        current=self.atlas_choice.currentData()
        self.atlas_choice.clear()
        self.atlas_choice.addItem("按固定分辨率展开","")
        for k,entry in records.items():
            at=entry["value"]
            if asset.is_chart(at) and "precision" in at:
                self.atlas_choice.addItem(f'{k}  ·  {at["resolution"]} px',k)
        preferred=self.studio.chart_name if current is None else current
        self.atlas_choice.setCurrentIndex(max(0,self.atlas_choice.findData(preferred)))
        self.sync_atlas_controls()
        self.sync()

    def sync(self,*_):
        self.last_report=None
        self.trials.clear()
        if not self.library.currentText():
            self.description.setText("先从参考照片建立样本，或从文件导入。")
            return
        name,s=self.current()
        self.physical_width.setValue(s["sizeMm"][0])
        self.physical_height.setValue(s["sizeMm"][1])
        for k,c in self.controls.items():
            c.setValue(s["params"][k])
        self.tint_value=s["params"]["tint"];self.tint.setText("底色 "+self.tint_value)
        self.description.setText(f'{PRESET_LABELS[s["preset"]]}　{s["sizeMm"][0]:g} × {s["sizeMm"][1]:g} mm　'
                                 f'原图可见约 {s["observedPixels"][0]:g} × {s["observedPixels"][1]:g} 像素')
        self.show_source()

    def apply_tab(self):
        layout=self.tab("绑定与烘焙")
        self.target,self.base=QComboBox(),QComboBox()
        self.orientation=combo({"xy":"XY 正面","xz":"XZ 水平面","yz":"YZ 侧面"})
        self.layer_type=combo({"surface":"替换表层材质","detail":"叠加细节纹理"})
        self.mix=number(.001,1,1.,3)
        self.wear=combo({"placed":"局部一次","repeat":"随底纹重复","none":"仅完好材质"})
        self.sx,self.sy=number(0,1,.5),number(0,1,.5)
        self.seed=QSpinBox();self.seed.setRange(0,2147483647)
        self.band=QCheckBox("按高度限定")
        self.h_axis=combo({"y":"Y 向上","z":"Z 向上","x":"X 向上"})
        self.lower,self.upper=number(-1000000,1000000,0),number(-1000000,1000000,1200)
        self.feather=number(0,100000,0)
        self.output=QLineEdit("SamplePBR");self.res=QComboBox()
        self.res.addItems(["128","256","512","1024","2048","4096"]);self.res.setCurrentText("1024")
        self.atlas_choice=QComboBox()
        self.atlas_choice.currentIndexChanged.connect(self.sync_atlas_controls)
        self.base.currentIndexChanged.connect(self.sync_atlas_controls)
        form=QFormLayout()
        form.addRow("输出材质",row(self.output,QLabel("新图集分辨率"),self.res))
        form.addRow("物理精度图集",self.atlas_choice)
        form.addRow("原有基底",self.base)
        form.addRow("作用表面",row(self.target,self.orientation,self.layer_type,QLabel("强度"),self.mix))
        form.addRow("磨损放置",row(self.wear,QLabel("相对位置 U、V"),self.sx,self.sy,QLabel("纹理种子"),self.seed))
        form.addRow(self.band,row(self.h_axis,self.lower,self.upper,QLabel("过渡 mm"),self.feather))
        layout.addLayout(form)
        self.list=QListWidget()
        layout.addWidget(row(self.action("加入当前样本",self.add_binding),self.action("移除所选",self.remove_binding),
                             self.action("上移",lambda:self.move_binding(-1)),self.action("下移",lambda:self.move_binding(1)),
                             self.action("读取已有配方",self.load_binding_recipe)))
        layout.addWidget(self.list,1)
        layout.addWidget(self.action("烘焙到模型",self.bake))

    def sync_atlas_controls(self,*_):
        self.atlas_choice.setEnabled(not bool(self.base.currentData()))
        self.res.setEnabled(not bool(self.base.currentData() or self.atlas_choice.currentData()))

    def add_binding(self):
        name,_=self.current()
        axes={"xy":([1,0,0],[0,1,0]),"xz":([1,0,0],[0,0,1]),"yz":([0,1,0],[0,0,1])}
        u,v=axes[self.orientation.currentData()]
        b=dict(sample=name,region=self.target.currentData(),u_axis=u,v_axis=v,seed=self.seed.value(),
               mode=self.layer_type.currentData(),strength=self.mix.value(),
               wear_mode=self.wear.currentData(),wear_positions=[[self.sx.value(),self.sy.value()]])
        if self.band.isChecked():
            b.update(height_band_mm=[self.lower.value(),self.upper.value()],height_axis={"x":[1,0,0],"y":[0,1,0],"z":[0,0,1]}[self.h_axis.currentData()],
                     feather_mm=self.feather.value())
        from .sample_bake import binding
        self.bindings.append(binding(b))
        self.refresh_bindings()

    def refresh_bindings(self):
        self.list.clear()
        for b in self.bindings:
            band=b.get("height_band_mm")
            where=f"  高度 {band[0]:g} 到 {band[1]:g} mm" if band else ""
            mode="细节" if b.get("mode")=="detail" else "表层"
            self.list.addItem(f'{mode}  {b["sample"]}  →  {b["region"]}{where}')

    def remove_binding(self):
        i=self.list.currentRow()
        if i>=0:self.bindings.pop(i);self.refresh_bindings()

    def move_binding(self,direction):
        i=self.list.currentRow(); dest=i+direction
        if i>=0 and 0<=dest<len(self.bindings):
            self.bindings.insert(dest,self.bindings.pop(i))
            self.refresh_bindings();self.list.setCurrentRow(dest)

    def load_binding_recipe(self):
        records=self.studio.mesh.records
        choices=[k for k,r in records.items() if asset.is_paint(r["value"]) and r["value"].get("application")=="base" and "sampleRecipe" in r["value"]]
        require(choices,"当前工程还没有样本烘焙配方")
        name,ok=QInputDialog.getItem(self,"读取配方","样本材质",choices,0,False)
        if ok:
            paint=records[name]["value"];recipe=paint["sampleRecipe"]
            self.output.setText(name);self.base.setCurrentIndex(max(0,self.base.findData(recipe["base"] or "")))
            self.atlas_choice.setCurrentIndex(max(0,self.atlas_choice.findData(recipe["chart"])))
            self.res.setCurrentText(str(paint["size"]));self.bindings=list(recipe["bindings"]);self.refresh_bindings()

    def bake(self):
        from .sample_bake import bake
        if not self.bindings:self.add_binding()
        name=name_of(self.output.text().strip())
        mesh=self.studio.mesh; draft=replace(mesh,records=mesh.records.copy())
        current=mesh.records.get(name,{}).get("value",{})
        recipe=current.get("sampleRecipe",{}) if isinstance(current,dict) else {}
        base=self.base.currentData() or None
        opts={"base":base,"resolution":int(self.res.currentText())}
        if not base and self.atlas_choice.currentData():
            opts["chart"]=self.atlas_choice.currentData()
        elif recipe and recipe.get("base")==base:
            opts["chart"]=recipe["chart"]
        layers=list(self.bindings)
        def finished(result):
            mesh.records=draft.records
            self.studio.dirty=True;self.studio.agent_panel.reset();self.studio.refresh_records()
            self.studio.paint_name=name;self.studio.chart_name=result["chart"];self.studio.display_material()
            self.reload()
            self.status.setText(f'已烘焙 {name}，{result["size"]} × {result["size"]}，可导出 GLB 或 PBR 贴图包。')
        self.task("正在按实物尺寸烘焙到目标表面…",lambda:bake(draft,name,layers,**opts),finished)

    def review_tab(self):
        layout=self.tab("对比与 UE")
        self.view=ImagePane()
        self.trials=QComboBox()
        self.camera=QLineEdit()
        self.camera.setPlaceholderText("当前 UE 关卡中的相机标签或完整路径")
        self.exposure=number(-12,20,5.)
        self.game_ev=QCheckBox("锁定场景曝光 EV")
        self.capture_size=combo({"3:2":"3:2","16:9":"16:9","1:1":"1:1","4:3":"4:3"})
        layout.addWidget(row(self.action("工坊双光照",lambda:self.trial(False)),self.action("UE 双光照",lambda:self.trial(True)),
                             self.action("配置 Unreal MCP",self.connect_ue),self.action("打开成品图对比",self.compare_file)))
        layout.addWidget(row(self.camera,self.capture_size,self.game_ev,self.exposure,self.action("采集 UE 参考机位",self.scene_capture)))
        layout.addWidget(self.view,1)
        self.numbers=QLabel();self.numbers.setWordWrap(True);layout.addWidget(self.numbers)
        layout.addWidget(row(QLabel("粗糙度候选"),self.trials,self.action("写回选中参数",self.accept_trial),self.action("保存对比图",self.save_review)))

    def connect_ue(self):
        current=connection()
        path,_=QFileDialog.getOpenFileName(self,"选择 Unreal MCP 服务端",current["server"],"程序 (*.exe);;所有文件 (*)")
        if path:
            project,ok=QInputDialog.getText(self,"连接编辑器","项目名称或 .uproject 路径（可留空）",text=current["project"])
            if ok:
                configure(path,project.strip());self.status.setText("已保存本机 Unreal MCP 配置")

    def trial(self,ue):
        _,s=self.draft()
        if ue:
            ev=self.exposure.value()
            fn=lambda:unreal_review(s,exposure_ev=ev)[:2]
        else:
            fn=lambda:review(s)
        self.task("UE 正在渲染材质样本…" if ue else "正在比较粗糙度候选…",fn,self.show_review)

    def show_review(self,data):
        im,report=data
        self.last_report=report
        self.review_image=im
        self.view.set_image(pixmap(im));self.trials.clear()
        for c in report.get("candidates",[]):
            self.trials.addItem(f'{c["roughness"]:.3f}',c["roughness"])
        self.trials.setCurrentIndex(self.trials.count()//2)
        lines=[]
        for role,entry in report.get("regions",{}).items():
            a,b=entry["reference"],entry["candidate"]
            lines.append(f'{"磨损" if role=="wear" else "完好面"} · 显示亮度 {a["medianLuma"]} → {b["medianLuma"]}，中位颜色差 ΔE76 {entry["medianColorDeltaE76"]}')
        self.numbers.setText("　".join(lines))
        self.status.setText("已完成对比 · "+report.get("renderer","图像"))

    def compare_raw(self,s,raw,extra=None):
        dlg=QDialog(self);dlg.setWindowTitle("点选成品图上同一块材质的四角");dlg.resize(810,580)
        body=QVBoxLayout(dlg);canvas=PhotoCanvas();canvas.load(image_from(raw));body.addWidget(canvas,1)
        body.addWidget(QLabel("按左上、右上、右下、左下点选。整图已对齐时可直接确认。"))
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept);buttons.rejected.connect(dlg.reject);body.addWidget(buttons)
        if dlg.exec():
            image,report=compare_capture(s,raw,canvas.quad)
            self.show_review((image,{**report,**(extra or {})}))

    def compare_file(self):
        _,s=self.draft()
        path,_=QFileDialog.getOpenFileName(self,"选择成品截图","",FILTER)
        if path:self.compare_raw(s,Path(path).read_bytes())

    def scene_capture(self):
        _,s=self.draft();cam=self.camera.text().strip()
        require(cam,"请填写 UE 相机名称")
        width,height=map(int,self.capture_size.currentData().split(":"))
        ev=self.exposure.value() if self.game_ev.isChecked() else None
        def done(data):
            _,report,raw=data
            self.compare_raw(s,raw,{"renderer":report["renderer"],"capture":report["capture"]})
        self.task("正在读取 UE 场景相机…",lambda:unreal_review(s,camera=cam,size=[960,round(960*height/width)],exposure_ev=ev),done)

    def accept_trial(self):
        name,s=self.draft()
        require(self.last_report and self.trials.count(),"先完成粗糙度对比")
        self.store(name,selected(s,self.last_report,self.trials.currentData()))

    def save_review(self):
        require(self.review_image is not None,"先完成一次材质对比")
        path,_=QFileDialog.getSaveFileName(self,"保存对比图","Material-review.png","PNG (*.png)")
        if path:
            self.review_image.save(path)
            if self.last_report:
                Path(path).with_suffix(".json").write_text(json.dumps(self.last_report,ensure_ascii=False,indent=2),"utf8")
            self.status.setText("已保存对比图和测量记录")
