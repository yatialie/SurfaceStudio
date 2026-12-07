"""Render the frozen prediction over the original FBX geometry and authored texture."""
import json
import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPainterPath, QPen

from surface import asset
from surface.importers import read_fbx
from tests.kaykit_case import CASE, permutations
from tests.kaykit_score import load_texture, rig_reference, sample_rgb


def render(points,uv,texture,size,colors=None,view=(.04,.07)):
    w,h=size
    yaw,pitch=view
    z=np.array([math.sin(yaw)*math.cos(pitch),math.sin(pitch),math.cos(yaw)*math.cos(pitch)])
    x=np.array([math.cos(yaw),0,-math.sin(yaw)])
    y=np.cross(z,x)
    xy=points @ np.stack([x,-y],axis=1)
    low,high=xy.min(axis=(0,1)),xy.max(axis=(0,1))
    scale=min((w-32)/(high[0]-low[0]),(h-20)/(high[1]-low[1]))
    offset=np.array([w/2,h/2])-scale*(high+low)/2
    def project(p):
        return np.asarray(p) @ np.stack([x,-y],axis=1)*scale+offset
    projected=xy*scale+offset
    depth=np.full((h,w),-np.inf)
    rgb=np.full((h,w,3),[244,247,248],dtype=np.uint8)
    light=np.array([-.36,.72,.69])
    for i,screen in enumerate(projected):
        a,b,c=screen
        v=b-a; u=c-a
        det=v[0]*u[1]-v[1]*u[0]
        if abs(det)<1e-8: continue
        left,top=np.maximum(0,np.floor(screen.min(0)).astype(int))
        right,bottom=np.minimum([w,h],np.ceil(screen.max(0)).astype(int)+1)
        if right<=left or bottom<=top:continue
        ys,xs=np.mgrid[top:bottom,left:right]
        dx,dy=xs+.5-a[0],ys+.5-a[1]
        wb=(dx*u[1]-dy*u[0])/det
        wc=(v[0]*dy-v[1]*dx)/det
        wa=1-wb-wc
        zs=points[i]@z
        d=wa*zs[0]+wb*zs[1]+wc*zs[2]
        dest=depth[top:bottom,left:right]
        active=(wa>=-1e-7)&(wb>=-1e-7)&(wc>=-1e-7)&(d>dest)
        if not active.any():continue
        dest[active]=d[active]
        n=np.cross(points[i,1]-points[i,0],points[i,2]-points[i,0])
        n/=max(1e-20,np.linalg.norm(n))
        if np.dot(n,z)<0:n=-n
        lit=.78+.22*max(0,np.dot(n,light))
        if colors is None:
            bary=np.stack((wa[active],wb[active],wc[active]),axis=-1)
            col=sample_rgb(texture,bary@uv[i])
        else:col=colors[i]
        rgb[top:bottom,left:right][active]=np.uint8(np.clip(col*lit,0,255))
    image=QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy()
    return image,project


def create():
    app=QGuiApplication.instance() or QGuiApplication([])
    m=asset.load(CASE/"prediction.surfasset")
    full=read_fbx(CASE/"Mage.fbx")
    vp,fp,_=permutations(full)
    names,joints,weights=rig_reference(CASE/"Mage.fbx")
    by_bone=weights[vp][m.triangles].mean(axis=1).argmax(axis=1)==names.index("upperarm.l")
    mask=np.zeros(len(fp),bool); mask[m.records["upperArm"]["value"]["faces"]]=True
    groups=np.array(full.meta["groups"])[full.data["polygon_groups"][full.face_polygons[fp]]]
    arm=groups=="Mage_ArmLeft"
    p=m.xyz[m.triangles]
    uv=full.data["texcoords"][full.data["corner_uv"][full.data["triangle_corners"][fp]]]
    texture=load_texture()
    color=np.tile([181,194,199],(len(p),1))
    color[mask&by_bone]=[83,182,152]
    color[mask&~by_bone]=[240,153,76]
    color[~mask&by_bone]=[191,125,204]
    white=QColor("#ffffff")
    canvas=QImage(1540,866,QImage.Format.Format_ARGB32)
    canvas.fill(QColor("#e9eff0"))
    painter=QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    def text(x,y,txt,size=16,shade="#233a40",bold=False):
        font=QFont("Microsoft YaHei UI");font.setPixelSize(size)
        font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        painter.setFont(font);painter.setPen(QColor(shade));painter.drawText(QPointF(x,y),txt)
    def card(x,y,w,h):
        painter.setPen(Qt.PenStyle.NoPen);painter.setBrush(white)
        painter.drawRoundedRect(QRectF(x,y,w,h),12,12)
    def image_box(x,y,w,h,coords,maps,rgb=None,view=(.04,.07)):
        img,proj=render(coords,maps,texture,(w*2,h*2),rgb,view)
        img=img.scaled(w,h,Qt.AspectRatioMode.IgnoreAspectRatio,Qt.TransformationMode.SmoothTransformation)
        painter.drawImage(x,y,img)
        return lambda point: proj(point)/2+np.array([x,y])
    def line(a,b,shade,width=1):
        painter.setPen(QPen(QColor(shade),width))
        painter.drawLine(QPointF(*a),QPointF(*b))
    def swatch(x,y,shade,caption):
        painter.fillRect(QRectF(x,y-12,14,14),QColor(shade))
        text(x+22,y+1,caption,15)
    text(32,49,"真实角色盲测  /  KayKit Mage",32,bold=True)
    text(33,79,"识别阶段只读匿名几何。以下图像在冻结选区和路径之后生成。",17,"#466169")
    card(25,101,500,704)
    text(46,143,"作者原始外观",21,bold=True)
    image_box(45,165,460,555,p,uv,view=(.10,.08))
    text(47,752,"原 FBX 绑定姿势，保留随附道具。",16)
    text(47,779,"模型作者 Kay Lousberg  ·  CC0",14,"#567077")
    card(544,101,971,366)
    text(567,143,"上臂选区与作者蒙皮参考",21,bold=True)
    swatch(569,174,"#53b698","选对的上臂")
    swatch(724,174,"#f0994c","多选的前臂")
    swatch(888,174,"#b5c2c7","其余左臂表面")
    proj=image_box(565,193,927,215,p[arm],uv[arm],color[arm],view=(.01,.15))
    seg=m.records["winding"]["value"]["anchors"]
    for a,b in seg:line(proj(a["xyz"]),proj(b["xyz"]),"#204f68",2.7)
    elbow=proj(joints["lowerarm.l"])
    line(elbow, [elbow[0],408],"#475a60")
    text(float(elbow[0])-42,430,"作者肘关节",14,"#475a60")
    text(570,448,"深蓝线为完整路径投影，包含手臂背面。",14,"#567077")
    card(544,486,971,319)
    text(567,526,"袖口候选与作者原始贴图",21,bold=True)
    proj=image_box(565,542,927,201,p[arm],uv[arm],view=(.01,.15))
    pred=json.loads((CASE/"prediction.json").read_text(encoding="utf-8"))
    cuff=proj([pred["cuffCandidateXmm"],1105,0])
    line([cuff[0],cuff[1]+33],[cuff[0],751],"#314f5a")
    text(float(cuff[0])-35,773,"袖口候选",15,"#314f5a")
    text(569,784,"灰色袖边过渡到肤色手部，两者在源文件里共用手臂网格。",14,"#567077")
    text(32,840,"参照：原 FBX 的 Mage_ArmLeft 节点、upperarm.l 蒙皮权重与 mage_texture 原贴图。",16,"#466169")
    painter.end()
    assert canvas.save(str(CASE/"comparison.png"))


if __name__=="__main__":
    create()
