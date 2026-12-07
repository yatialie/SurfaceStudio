import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QTransform
from PySide6.QtWidgets import QWidget

from .wrap import Wrap
from .model import SurfaceError
from .cells import bases


class UVCanvas(QWidget):
    sampled = Signal(object)
    missed = Signal()

    def __init__(self):
        super().__init__()
        self.mapping = None
        self.edges = QPainterPath()
        self.marker = None
        self.art = None
        self.setMinimumSize(280,230)

    def set_chart(self, mesh, record, paint=None):
        self.mapping = None
        self.edges = QPainterPath()
        self.marker = None
        self.art=QImage.fromData(paint["albedo"],"PNG") if paint is not None else None
        if record is not None:
            coords = np.asarray(record["cornerUV"])
            self.mapping = Wrap("ok",{},uv=coords,faces=np.asarray(record["faces"]),mesh=mesh,
                                bases=bases(record))
            step = max(1,int(np.ceil(len(coords)/6500)))
            for a,b,c in coords[::step]:
                self.edges.moveTo(a[0],1-a[1])
                self.edges.lineTo(b[0],1-b[1])
                self.edges.lineTo(c[0],1-c[1])
                self.edges.closeSubpath()
        self.update()

    def box(self):
        size = max(10,min(self.width(),self.height())-96)
        return QRectF((self.width()-size)/2,(self.height()-size)/2,size,size)

    def paintEvent(self,event):
        p = QPainter(self)
        p.fillRect(self.rect(),QColor("#1a1f25"))
        if self.mapping is None:
            p.setPen(QColor("#aab9c2"))
            p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"展开表面并保存 UV 后，可点击母版查看三维位置")
            return
        b = self.box()
        size = b.width()/10
        if self.art is not None:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(b,self.art)
        else:
            for i in range(10):
                for j in range(10):
                    p.fillRect(QRectF(b.left()+i*size,b.top()+j*size,size+.5,size+.5),
                               QColor("#263a40" if (i+j)%2 else "#344a50"))
        trans = QTransform()
        trans.translate(b.left(),b.top())
        trans.scale(b.width(),b.height())
        p.setPen(QPen(QColor(132,194,187,35 if self.art is not None else 105),.65))
        p.drawPath(trans.map(self.edges))
        p.setPen(QPen(QColor("#83d7bc"),1))
        p.drawRect(b)
        p.setPen(QColor("#a6b8bd"))
        p.drawText(QPointF(b.left(),b.bottom()+23),"0")
        p.drawText(QPointF(b.right()-20,b.bottom()+23),"1  U")
        p.drawText(QPointF(b.left()-30,b.top()+5),"1  V")
        if self.marker is not None:
            u,v = self.marker
            point = QPointF(b.left()+u*b.width(),b.bottom()-v*b.height())
            p.setPen(QPen(QColor("#ffbd71"),2))
            p.drawEllipse(point,5,5)

    def mousePressEvent(self,event):
        box = self.box()
        pos = event.position()
        if self.mapping is not None and box.contains(pos):
            self.marker = ((pos.x()-box.left())/box.width(),(box.bottom()-pos.y())/box.height())
            try:
                point=self.mapping.at_uv(*self.marker)
            except SurfaceError:
                self.marker=None
                self.missed.emit()
            else:
                self.sampled.emit(point)
            self.update()
