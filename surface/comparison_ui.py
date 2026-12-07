"""Desktop controls over the same reference comparison called by an Agent."""
from dataclasses import replace
from math import cos, radians, sin
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
                              QLabel, QPushButton, QSizePolicy, QVBoxLayout)

from .asset import is_paint
from .material import png
from .reference_compare import comparison


class ImagePane(QLabel):
    def __init__(self):
        super().__init__("选择一张参考图后更新对比")
        self.source=QPixmap()
        self.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(275)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background:#161d22;border:1px solid #394752;color:#a8b9c1")

    def set_image(self,pixmap):
        self.source=pixmap
        self.refresh()

    def refresh(self):
        if not self.source.isNull():
            self.setPixmap(self.source.scaled(self.contentsRect().size(),Qt.AspectRatioMode.KeepAspectRatio,
                                              Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.refresh()


def comparison_description(report):
    if report.get("map")=="sample-review":
        return f"材质样本 {report['sample']}　·　{report['renderer']}"
    score=report.get("silhouette")
    text="左侧参考图　右侧模型" if report["layout"]=="side_by_side" else "参考图与模型叠加"
    if report["layout"]=="silhouette":
        text="青色为参考图独有区域　橙色为模型独有区域　浅灰为重合区域"
    if score:
        text+=f"　·　轮廓交并比 {score['intersectionOverUnion']:.1%}　覆盖参考轮廓 {score['referenceCoverage']:.1%}"
    elif not report["referenceHasForegroundAlpha"]:
        text+="　·　透明底参考图可量化轮廓重合"
    if not report.get("modelVisible",True):
        text+="　·　取景内没有模型"
    elif report["modelClippedAtCanvas"]:
        text+="　·　部分模型超出画面"
    return text


class ComparisonDialog(QDialog):
    def __init__(self,studio):
        super().__init__(studio)
        self.studio=studio
        self.setWindowTitle("参考图与模型对比")
        self.resize(1120,720)
        self.reference_path=None
        self.current_bytes=None
        body=QVBoxLayout(self)
        head=QHBoxLayout()
        self.reference=QLabel("请选择参考图")
        self.reference.setTextFormat(Qt.TextFormat.PlainText)
        self.session_refs=QComboBox()
        self.session_refs.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.session_refs.setMinimumContentsLength(12)
        self.session_refs.activated.connect(self.use_session_reference)
        choose=QPushButton("打开参考图")
        choose.clicked.connect(self.choose_reference)
        head.addWidget(choose);head.addWidget(self.session_refs);head.addWidget(self.reference,1)
        body.addLayout(head)

        form=QGridLayout()
        self.layout_mode=self.combo([("并排","side_by_side"),("半透明叠加","overlay"),("轮廓差异","silhouette")])
        self.projection=self.combo([("正交","orthographic"),("透视","perspective")])
        self.lighting=self.combo([("中性光","neutral"),("工作室","studio"),("侧光","side")])
        self.paint=QComboBox()
        self.surface=self.combo([("正常显示",None),("白模","clay"),("底色","albedo"),("粗糙度","roughness"),
                                 ("金属度","metallic"),("法线图","normal"),("环境遮蔽","ao")])
        self.region=QComboBox()
        for column,(name,widget) in enumerate([("对比方式",self.layout_mode),("投影",self.projection),("光照",self.lighting),
                                               ("材质",self.paint),("显示",self.surface),("局部取景",self.region)]):
            form.addWidget(QLabel(name),0,column)
            form.addWidget(widget,1,column)
        self.yaw=self.number(38,-180,180)
        self.pitch=self.number(18,-90,90)
        self.fov=self.number(38,10,100)
        self.zoom=self.number(1,.1,8,.05)
        self.x=self.number(0,-200,200)
        self.y=self.number(0,-200,200)
        for column,(name,widget) in enumerate([("左右角度 °",self.yaw),("上下角度 °",self.pitch),("视野 °",self.fov),("缩放",self.zoom),
                                               ("水平偏移 %",self.x),("垂直偏移 %",self.y)]):
            form.addWidget(QLabel(name),2,column)
            form.addWidget(widget,3,column)
        body.addLayout(form)

        controls=QHBoxLayout()
        self.preset=self.combo([("视角预设",None),("当前工作台","current"),("三分之四",(38,18)),
                                ("正视",(0,0)),("右视",(90,0)),("背视",(180,0)),("俯视",(0,90))])
        self.preset.activated.connect(self.choose_view)
        self.opacity=self.number(50,0,100,5)
        self.opacity.setSuffix(" %")
        self.capture=QPushButton("更新对比");self.capture.setObjectName("primary")
        self.capture.clicked.connect(self.update_comparison)
        save=QPushButton("保存对比图")
        save.clicked.connect(self.save_comparison)
        controls.addWidget(self.preset);controls.addWidget(QLabel("叠加透明度"));controls.addWidget(self.opacity)
        controls.addStretch();controls.addWidget(save);controls.addWidget(self.capture)
        body.addLayout(controls)

        self.preview=ImagePane();body.addWidget(self.preview,1)
        self.info=QLabel("可以移动、缩放模型取景来对齐参考图。")
        self.info.setWordWrap(True);self.info.setTextFormat(Qt.TextFormat.PlainText)
        body.addWidget(self.info)
        self.reload_choices()

    @staticmethod
    def combo(items):
        widget=QComboBox()
        for title,value in items:widget.addItem(title,value)
        return widget

    @staticmethod
    def number(value,lo,hi,step=1):
        widget=QDoubleSpinBox()
        widget.setRange(lo,hi);widget.setDecimals(2 if step<1 else 0)
        widget.setSingleStep(step);widget.setValue(value)
        return widget

    def reload_choices(self):
        mesh=self.studio.mesh
        previous=self.paint.currentData() if self.paint.count() else self.studio.paint_name
        previous_region=self.region.currentData()
        self.paint.clear();self.paint.addItem("白模",None)
        self.region.clear();self.region.addItem("全模型",None)
        for key,entry in mesh.records.items():
            value=entry["value"]
            if is_paint(value):self.paint.addItem(key,key)
            if isinstance(value,dict) and value.get("kind")=="surface-region/1":self.region.addItem(key,key)
        self.paint.setCurrentIndex(max(0,self.paint.findData(previous)))
        self.region.setCurrentIndex(max(0,self.region.findData(previous_region)))
        session=self.studio.agent_panel.session
        self.session_refs.clear();self.session_refs.addItem("会话素材",None)
        if session:
            for key,item in session.header()["art"].items():
                self.session_refs.addItem(f"{item['description']} · {key[:6]}",item["sha256"])
        self.session_refs.setEnabled(self.session_refs.count()>1)

    def set_reference(self,path):
        self.reference_path=Path(path)
        self.reference.setText(self.reference_path.name)

    def choose_reference(self):
        name,_=QFileDialog.getOpenFileName(self,"打开参考图","","图像 (*.png *.jpg *.jpeg *.webp *.tif *.tiff)")
        if name:self.set_reference(name)

    def use_session_reference(self,index):
        session=self.studio.agent_panel.session
        sha=self.session_refs.itemData(index)
        if session and sha:
            self.set_reference(session.folder/"art"/(sha+".png"))
            self.reference.setText(self.session_refs.itemText(index))

    def choose_view(self,index):
        preset=self.preset.itemData(index)
        if preset=="current":
            from math import degrees
            viewport=self.studio.viewport
            preset=((degrees(viewport.yaw)+180)%360-180,degrees(viewport.pitch))
        if preset:
            self.yaw.setValue(preset[0]);self.pitch.setValue(preset[1])

    def update_comparison(self):
        if self.reference_path is None:
            self.info.setText("先打开一张参考图，或选择 Agent 会话中已添加的素材。")
            return
        if self.studio.busy:
            self.info.setText("工作台正在处理上一项操作。")
            return
        self.reload_choices()
        mesh=replace(self.studio.mesh,records=self.studio.mesh.records.copy())
        yaw,pitch=radians(self.yaw.value()),radians(self.pitch.value())
        eye=(cos(pitch)*sin(yaw),sin(pitch),cos(pitch)*cos(yaw))
        up=(-sin(pitch)*sin(yaw),cos(pitch),-sin(pitch)*cos(yaw))
        if self.studio.viewport.z_up:
            eye=(eye[0],-eye[2],eye[1]);up=(up[0],-up[2],up[1])
        path=self.reference_path
        options=dict(paint=self.paint.currentData(),region=self.region.currentData(),eye=eye,up=up,
                     layout=self.layout_mode.currentData(),surface=self.surface.currentData(),
                     projection=self.projection.currentData(),fov=self.fov.value(),zoom=self.zoom.value(),
                     offset=(self.x.value()/100,self.y.value()/100),lighting=self.lighting.currentData(),
                     opacity=self.opacity.value()/100)
        self.info.setText("正在渲染当前模型…")

        def work():
            try:
                result,report=comparison(mesh,path.read_bytes(),**options)
                return png(result),report,None
            except (ValueError,OSError,KeyError) as exc:
                return None,None,str(exc)

        def done(result):
            data,report,error=result
            if error:
                self.info.setText(error)
                self.studio.status.setText("参考对比未完成")
                return
            pixmap=QPixmap();pixmap.loadFromData(data,"PNG")
            self.current_bytes=data
            self.preview.set_image(pixmap)
            self.info.setText(comparison_description(report))
            self.studio.status.setText("已更新参考图对比")
        self.studio.submit("正在渲染参考图对比…",work,done)

    def save_comparison(self):
        if not self.current_bytes:return
        name,_=QFileDialog.getSaveFileName(self,"保存对比图","参考对比.png","PNG (*.png)")
        if name:
            try:Path(name).write_bytes(self.current_bytes)
            except OSError as exc:self.info.setText(str(exc))


def show_agent_comparison(parent,session,report):
    window=QDialog(parent)
    window.setWindowTitle(f"Agent 参考图对比 · 第 {report['revision']} 版")
    window.resize(1050,640)
    layout=QVBoxLayout(window)
    pane=ImagePane()
    pane.set_image(QPixmap(str(session.folder/"previews"/report["previewImage"])))
    layout.addWidget(pane,1)
    layout.addWidget(QLabel(comparison_description(report)))
    window.exec()
