import json
from pathlib import Path
import threading
import uuid

from PySide6.QtCore import QStandardPaths, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication,QComboBox,QFileDialog,QHBoxLayout,QLabel,QLineEdit,
                               QPlainTextEdit,QPushButton,QVBoxLayout,QWidget)

from . import asset
from .agent import Session
from .agent_driver import drive,mcp_command


class AgentPanel(QWidget):
    snapshot_ready=Signal(object)

    def __init__(self,studio):
        super().__init__()
        self.studio=studio
        self.session=None
        self.pending_art=[]
        self.seen=-1
        self.synced=0
        self.cancel=None
        self.reading=False
        self.snapshot_ready.connect(self.accept_snapshot)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(14,14,14,12)
        title=QLabel("Agent 工作台");title.setObjectName("section")
        layout.addWidget(title)
        self.backend=QComboBox()
        self.backend.addItems(["本机 Codex · ChatGPT 登录","OpenAI Responses API","外部 Agent · MCP"])
        layout.addWidget(self.backend)
        self.model=QLineEdit()
        self.model.setPlaceholderText("模型名称（留空沿用默认模型）")
        layout.addWidget(self.model)
        self.log=QPlainTextEdit();self.log.setReadOnly(True)
        self.log.setPlaceholderText("模型的请求、工具返回和最终答复会显示在这里。")
        layout.addWidget(self.log,3)
        self.prompt=QPlainTextEdit()
        self.prompt.setPlaceholderText("例如，识别桌板和把手，沿前缘画金色花纹，为整件道具展 UV 并导出 GLB。")
        layout.addWidget(self.prompt,1)
        self.send=QPushButton("发送给 Agent");self.send.setObjectName("primary")
        self.stop=QPushButton("停止");self.stop.setEnabled(False)
        self.send.clicked.connect(self.start)
        self.stop.clicked.connect(self.interrupt)
        buttons=QHBoxLayout();buttons.addWidget(self.send,1);buttons.addWidget(self.stop)
        self.comparison=QPushButton("对比结果")
        self.comparison.setEnabled(False)
        self.comparison.clicked.connect(self.open_comparison)
        buttons.addWidget(self.comparison)
        layout.addLayout(buttons)
        others=QHBoxLayout()
        for text,fn in (("素材",self.add_image),("选点",self.attach_pick),("连接",self.copy_connection),("会话",self.reopen),("目录",self.open_folder)):
            btn=QPushButton(text);btn.clicked.connect(fn);others.addWidget(btn)
        layout.addLayout(others)
        self.note=QLabel("工具在本机执行。模型读取当前任务和工具观测。")
        self.note.setWordWrap(True);self.note.setObjectName("dim");layout.addWidget(self.note)
        self.timer=QTimer(self);self.timer.setInterval(600);self.timer.timeout.connect(self.poll);self.timer.start()

    def reset(self):
        self.session=None;self.pending_art=[];self.seen=-1;self.synced=0
        self.log.clear();self.prompt.clear()
        self.comparison.setEnabled(False)

    def attach(self,session):
        self.session=session;self.synced=session.header()["revision"];self.seen=-1
        self.poll()

    def reopen(self):
        if self.studio.busy:return
        f,_=QFileDialog.getOpenFileName(self,"打开 Agent 会话","","Agent 会话 (session.json)")
        if f:
            try:self.studio.open_session(Path(f).parent)
            except (ValueError,OSError,KeyError) as e:self.note.setText(str(e))

    def add_image(self):
        if self.cancel is not None:return
        file,_=QFileDialog.getOpenFileName(self,"添加绘图素材","","图像 (*.png *.jpg *.jpeg *.webp)")
        if file:
            if self.session is None:self.pending_art.append(file)
            else:self.session.add_file(file,Path(file).stem)
            self.note.setText("已添加绘图素材 "+Path(file).name)

    def attach_pick(self):
        point=getattr(self.studio,"last_pick",None)
        if point is None:
            self.note.setText("先点选三维模型上的面或母版 UV 上的点。");return
        self.prompt.appendPlainText("我指定的表面参考点："+json.dumps(point,ensure_ascii=False))

    def ensure(self,task):
        if self.session is None:
            location=Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
            folder=location/"sessions"/uuid.uuid4().hex
            self.session=Session.create(self.studio.mesh,folder,task,self.studio.selection)
            for file in self.pending_art:self.session.add_file(file,Path(file).stem)
            self.pending_art=[]
            return True
        return False

    def start(self):
        if self.studio.busy or self.studio.mesh is None:return
        task=self.prompt.toPlainText().strip()
        if not task:self.note.setText("请输入本轮任务。");return
        backend=("codex","openai","external")[self.backend.currentIndex()]
        model=self.model.text().strip() or None
        self.cancel=threading.Event()
        cancel=self.cancel
        self.send.setEnabled(False);self.stop.setEnabled(backend!="external")
        self.prompt.clear()
        def work():
            try:
                created=self.ensure(task)
                if not created:self.session.followup(task)
                if backend=="external":return None
                return drive(self.session,backend,model,cancel)
            except Exception as e:return {"error":str(e)}
        def done(result):
            self.cancel=None;self.send.setEnabled(True);self.stop.setEnabled(False)
            self.sync()
            self.poll()
            if result and "error" in result:
                self.note.setText(result["error"][:750])
                self.studio.status.setText("Agent 本轮中止，已提交的编辑可以继续使用")
            elif backend=="external":
                self.note.setText("会话已就绪。复制 MCP 连接交给模型，工具调用将在此同步。")
            elif result and result.get("delivery"):
                receipt=result["delivery"];label={"base":"基础 PBR","decorated":"带装饰 PBR","weathered":"分层写实 PBR"}.get(receipt["application"],"PBR")
                status="部分交付" if result["status"]=="partial" else "已交付"
                self.note.setText(f"{status} · {label} · {receipt['file']}")
            else:self.note.setText("本轮结束。可以继续提出修改或保存资产。")
        self.studio.submit("Agent 正在执行任务…",work,done)

    def interrupt(self):
        if self.cancel is not None:
            self.cancel.set();self.note.setText("已请求停止。正在执行的几何工具将在事务边界结束。")

    def copy_connection(self):
        if self.session is None:
            self.note.setText("先在外部 Agent 模式发送任务，创建本模型的会话。");return
        cmd,args,cwd=mcp_command(self.session)
        QApplication.clipboard().setText(json.dumps({"mcpServers":{"surface":{"command":cmd,"args":args,"cwd":cwd}}},
                                                     ensure_ascii=False,indent=2))
        self.note.setText("已复制本次会话的 MCP 配置。")

    def open_folder(self):
        if self.session:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.session.folder)))

    def open_comparison(self):
        if self.session is None:return
        info=self.session.header().get("lastReferenceComparison")
        if info:
            from .comparison_ui import show_agent_comparison
            show_agent_comparison(self,self.session,info)

    def sync(self):
        if self.session is None:return
        state=self.session.header()
        if state["revision"]<=self.synced:return
        latest=asset.load(self.session.snapshot(state["revision"]))
        self.apply_records(latest,state["revision"])

    def apply_records(self,latest,revision):
        self.studio.mesh.records=latest.records
        self.studio.mesh.format_version=latest.format_version
        self.studio.dirty=True;self.synced=revision
        self.studio.refresh_records()
        self.studio.status.setText(f"已同步 Agent 的第 {self.synced} 次编辑")

    def accept_snapshot(self,payload):
        self.reading=False
        session,rev,mesh=payload
        if self.session is session and rev>self.synced and mesh is not None:self.apply_records(mesh,rev)

    def poll(self):
        if self.session is None or not self.session.index.exists():return
        state=self.session.header()
        stamp=(state.get("eventCount",len(state.get("events",[]))),len(state["messages"]),state["status"])
        if stamp!=self.seen:
            self.seen=stamp
            state=self.session.read(recent=45)
            self.comparison.setEnabled(bool(state.get("lastReferenceComparison")))
            lines=["任务　"+state["task"]]
            for e in state["events"][-45:]:
                lines.append(f"{e['step']:02d}  {'✓' if e['ok'] else '×'}  {e['tool']}")
                r=e["result"]
                if isinstance(r,dict):
                    if "error" in r:lines.append("    "+str(r["error"])[:240])
                    elif e["tool"]=="finish":lines.append(str(r.get("message",r.get("action",""))))
                    elif e["tool"]=="bind_prop_part":lines.append(f"    {r['role']} · {r['faces']} 面　{r['evidence']}")
                    elif e["tool"]=="generate_texture_source":lines.append("    图像生成任务 · "+str(r.get("name","")))
                    elif e["tool"]=="register_texture_source":lines.append(f"    已嵌入图源 {r['source']} · {r['size'][0]} × {r['size'][1]}")
                    elif e["tool"]=="bake_material_stack":lines.append(f"    {len(r['layers'])} 个有效层 · AO 探针 {r['ambient'].get('probes',0):,}")
                    elif e["tool"]=="export_texture_set":lines.append(f"    {r['maps']} 张通道与遮罩 · {r['file']}")
                    elif e["tool"]=="compare_reference":
                        score=r.get("silhouette")
                        suffix=f" · 轮廓交并比 {score['intersectionOverUnion']:.1%}" if score else ""
                        lines.append(f"    第 {r['revision']} 版参考图对比"+suffix)
                    elif e["tool"]=="check_model_export":
                        lines.append(f"    导出检查 · {r['errors']} 个错误，{r['warnings']} 个提示")
                    elif e["tool"]=="unwrap_prop":lines.append(f"    {r['islands']} 个 UV 岛 · 占用 {r['occupancy']:.1%}")
                    elif e["tool"]=="verify_prop":
                        if r.get("stackCheck"):
                            ck=r["stackCheck"];lines.append(f"    图层核验 {'通过' if ck['passed'] else '需要复查'} · 越界像素 {sum(ck['offTargetMaskPixels'].values())}")
                        elif r.get("printCheck"):
                            ck=r["printCheck"];lines.append(f"    {ck['mipSize']} 级面板印花 · 笔画重合度 {ck['artworkIoU']:.1%}")
                        else:lines.append(f"    实测墨迹 {r['actualInkWidthMm']:.2f} mm · 倒角弧长 {r['bevelArcMm']:.2f} mm" if "actualInkWidthMm" in r else "    整模基础 PBR 已核验")
                        if r.get("mipCheck"):
                            ck=r["mipCheck"];lines.append(f"    {ck['mipSize']} 级别双边连续性 · {'通过' if ck['passed'] else '需调整密度'}")
                    elif e["tool"]=="mark_landmark":lines.append(f"    {r['name']}  ±{r['uncertainty']}\n    {r['evidence']}")
                    elif e["tool"]=="compare_arm_references" and "elbow" in r:
                        low,high=r["elbow"]["workingInterval"]
                        lines.append(f"    三组比例参照 · 肘站位 {low:.1f}～{high:.1f}")
                    elif e["tool"]=="trace_from_plan" and r.get("status")=="ok":
                        lines.append(f"    {r['turns']:+d} 圈 · 轴向覆盖估计 {100*r['axialCoverageOfEstimate']:.1f}%")
                    elif e["tool"]=="verify_paint" and "inkInPreJointCells" in r:
                        lines.append(f"    {100*r['inkInPreJointCells']:.1f}% 墨迹位于参照预测的肘前面片")
                    elif "status" in r:lines.append("    "+str(r["status"]))
                    elif "inkPixels" in r:lines.append(f"    {r['size']}²  ·  {r['inkPixels']:,} 个着色像素")
            self.log.setPlainText("\n".join(lines))
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
        if self.isVisible() and state["revision"]>self.synced and not self.reading and (
                not self.studio.busy or self.cancel is not None):
            self.reading=True
            s,rev=self.session,state["revision"]
            def load_revision():
                try:mesh=asset.load(s.snapshot(rev))
                except (ValueError,OSError):mesh=None
                self.snapshot_ready.emit((s,rev,mesh))
            QThreadPool.globalInstance().start(load_revision)
