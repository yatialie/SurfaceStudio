"""Author actual reusable colour, opacity, roughness, height and varnish images for wear layers."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt

from .material import png
from .model import require
from .texture_source import build_source


# Pigment (sRGB), effect roughness, signed maximum height in mm, residual varnish.
STYLES={
    "scratch":("#d9c39f",.57,-.11,.29),"gouge":("#765139",.74,-.48,.04),
    "chip":("#dec59c",.73,-.18,.07),"engraving":("#503b2e",.78,-.62,.035),
    "tea":("#80502f",.66,.048,.34),"dust":("#b3ac9c",.88,.09,.15),
    "ink":("#263d43",.61,.009,.24),"polish":("#ffffff",.27,-.008,.78)}
LABELS={"scratch":"浅划痕","gouge":"深刀痕","chip":"边缘掉漆","engraving":"刻字",
        "tea":"干杯圈与茶渍","dust":"积灰","ink":"墨斑","polish":"接触抛光"}


def field(size,coarse,seed):
    w,h=size;cw,ch=coarse
    values=np.random.default_rng(seed).random((max(2,int(ch)),max(2,int(cw))),dtype=np.float32)
    return np.asarray(Image.fromarray(values).resize((w,h),Image.Resampling.BICUBIC)).clip(0,1)


def from_mask(kind,mask,size_mm,seed=0,*,tint=None,height_mm=None,roughness=None,coat=None,label=None):
    from PIL import ImageColor
    require(kind in STYLES and type(seed) is int and 0<=seed<2**31,"未知痕迹类型或随机种子")
    alpha=np.asarray(mask)
    require(alpha.ndim==2 and alpha.dtype==np.uint8 and 8<=min(alpha.shape)<=max(alpha.shape)<=8192,"遮罩需为 8 位灰度图")
    h,w=alpha.shape;sx,sy=map(float,size_mm)
    require(0<min(sx,sy) and np.isfinite([sx,sy]).all() and abs(sx/sy-w/h)<.015*max(1,w/h),"贴图与实物长宽比不一致")
    palette,rr,hh,cc=STYLES[kind]
    color=np.array(ImageColor.getrgb(tint or palette),dtype="f4")
    require(color.shape==(3,),"色值应为 RGB，透明度由独立遮罩控制")
    rr=rr if roughness is None else float(roughness);hh=hh if height_mm is None else float(height_mm)
    cc=cc if coat is None else float(coat)
    require(np.isfinite([rr,hh,cc]).all() and 0<=rr<=1 and 0<=cc<=1 and abs(hh)<=8,"材质数值超出范围")
    cov=alpha.astype("f4")/255.
    low=field((w,h),(sx/8,sy/8),seed+41)
    grain=field((w,h),(sx/2.8,sy/.62),seed+53)
    powder=field((w,h),(sx/.68,sy/.68),seed+79)
    bump=field((w,h),(sx/1.7,sy/.9),seed+93)
    finish=field((w,h),(sx/3.8,sy/2.2),seed+105)
    def gray(f):return png(Image.fromarray(np.rint(np.clip(f,0,1)*255).astype("u1")))
    if kind in ("scratch","gouge","engraving","chip"):
        distance=distance_transform_edt(alpha>45,sampling=(sy/h,sx/w)).astype("f4")
        # A V-shaped cut, with irregular fibres on the sides and an uneven bottom.
        section=np.clip(distance/(.42 if kind=="scratch" else .95),0,1)
        profile=np.clip(.12+.77*section+.20*(bump-.5)+.10*grain,0,1)
        pigment=.89+.16*low+.17*(grain-.5)+.13*(powder-.5)
    elif kind=="dust":
        profile=np.clip(.14+.42*bump+.53*powder**2,0,1)
        pigment=.88+.16*low+.22*(powder-.5)
    else:
        profile=np.clip(.16+.32*bump+.46*cov+.12*grain,0,1)
        pigment=.84+.26*low+.18*(grain-.5)+.14*(powder-.5)
    rgba=np.empty((h,w,4),dtype="u1")
    rgba[:,:,:3]=np.rint(color*pigment[:,:,None]).clip(0,255)
    rgba[:,:,3]=alpha
    empty=alpha==0
    rgba[empty,:3]=0
    extent=[min(hh,0.),max(hh,0.)] if hh!=0 else [-.001,.001]
    height=np.where(empty,0.,hh*profile)
    levels=(height-extent[0])/(extent[1]-extent[0])
    rough=rr+.10*(finish-.5)+.065*(powder-.5)
    maps={"coverage":png(Image.fromarray(alpha)),"roughness":gray(np.where(empty,.5,rough)),
          "height":png(Image.fromarray(np.rint(levels.clip(0,1)*65535).astype("<u2"))),
          "clearcoat":gray(np.where(empty,0.,cc+(finish-.5)*min(.11,2*cc,2-2*cc))),
          "coatRoughness":gray(np.where(empty,.5,rough+.035*(low-.5)))}
    if kind!="polish" or tint is not None:maps["albedo"]=png(Image.fromarray(rgba))
    info={"origin":"surface-studio-overlay","overlayKind":kind,"description":label or LABELS[kind],
          "sizeMm":[sx,sy],"heightRangeMm":extent,"seed":seed}
    return build_source(maps,sx,info)


def generate(kind,width_mm=100.,height_mm=65.,pixels=768,seed=7,text="林 97",*,depth_mm=None,tint=None):
    require(kind in STYLES and type(seed) is int and 0<=seed<2**31 and type(pixels) is int and 64<=pixels<=4096,
            "请选择痕迹类型、64–4096 像素的长边和非负种子")
    require(np.isfinite([width_mm,height_mm]).all() and 0<min(width_mm,height_mm)<=max(width_mm,height_mm)<=10000,
            "请输入有效的实物宽高（mm）")
    scale=pixels/max(width_mm,height_mm)
    w,h=round(width_mm*scale),round(height_mm*scale)
    require(min(w,h)>=8,"素材过窄，请增加长边像素")
    x=(np.arange(w,dtype="f4")[None,:]+.5)/w;y=(np.arange(h,dtype="f4")[:,None]+.5)/h
    rng=np.random.default_rng(seed)
    coarse=field((w,h),(9,7),seed+1);grain=field((w,h),(width_mm/2,height_mm/.65),seed+2)
    fine=field((w,h),(width_mm/.6,height_mm/.6),seed+3)
    if kind=="engraving":
        require(isinstance(text,str) and 0<len(text.strip())<=80,"输入 1–80 个刻字字符")
        fontfile=next((Path("C:/Windows/Fonts")/p for p in ("simkai.ttf","msyh.ttc","simsun.ttc") if (Path("C:/Windows/Fonts")/p).is_file()),None)
        require(fontfile is not None,"系统需要一个可用的中文字体")
        font=ImageFont.truetype(str(fontfile),200)
        box=font.getbbox(text)
        k=min(.86*w/max(1,box[2]-box[0]),.72*h/max(1,box[3]-box[1]))
        font=ImageFont.truetype(str(fontfile),max(8,round(k*200)))
        box=font.getbbox(text);im=Image.new("L",(w,h));draw=ImageDraw.Draw(im)
        draw.text(((w-box[2]+box[0])*.5-box[0],(h-box[3]+box[1])*.5-box[1]),text,font=font,fill=250)
        a=np.asarray(im,dtype="f4")/255*(.82+.18*grain)
    elif kind in ("scratch","gouge"):
        im=Image.new("L",(w,h));draw=ImageDraw.Draw(im)
        count=29 if kind=="scratch" else 5
        for _ in range(count):
            sx,sy=rng.uniform(.08,.51)*w,rng.uniform(.14,.86)*h
            dx=rng.uniform(.19,.52)*w;dy=rng.uniform(-.23,.16)*h
            t=np.linspace(0,1,54)
            xc=sx+dx*t;yc=sy+dy*t+np.sin(np.pi*t)*rng.uniform(-.018,.018)*h
            radius=(rng.uniform(.17,.45) if kind=="scratch" else rng.uniform(.50,1.05))*scale
            r=radius*np.sin(t*np.pi)**.55
            off=np.array([-dy,dx])/np.hypot(dx,dy)
            mid=np.column_stack((xc,yc));shape=np.vstack((mid+off*r[:,None],(mid-off*r[:,None])[::-1]))
            draw.polygon([tuple(q) for q in shape],fill=int(rng.integers(93,255)))
        a=np.asarray(im,dtype="f4")/255*(.80+.20*grain)
    elif kind=="tea":
        xx=(x-.49)*width_mm;yy=(y-.49)*height_mm
        radius=min(width_mm,height_mm)*.355;theta=np.arctan2(yy,xx)
        rr=np.hypot(xx,yy*1.06)-radius-.46*np.sin(5*theta+seed)-.28*(coarse-.5)
        ring=np.exp(-(rr/(.85+fine*.8))**2)*np.clip(.60+.36*np.sin(theta+seed)+.28*np.cos(3*theta),.06,1.)
        a=np.maximum(ring,np.clip(-rr/2,0,1)*(.09+.16*coarse+.055*grain))
        for _ in range(6):
            xx0,yy0=rng.uniform(.68,.92),rng.uniform(.58,.85)
            r=rng.uniform(.006,.032)*min(w,h)
            a=np.maximum(a,np.clip(1.35-np.hypot((x-xx0)*w,(y-yy0)*h)/r,0,1)*rng.uniform(.30,.75))
    elif kind=="dust":
        bank=np.exp(-((y-.29-.065*coarse)/.235)**2)*np.exp(-((x-.52)/.49)**4)
        a=bank*(.21+.43*coarse+.49*np.clip((fine-.40)/.51,0,1)**1.6)
    elif kind=="chip":
        band=np.exp(-((y-.5)*height_mm/(.7+3.*coarse))**2)
        a=band*np.clip((grain+.52*coarse-.38)*1.4,0,1)*np.sin(np.pi*x)**.55
    elif kind=="ink":
        a=np.zeros((h,w),dtype="f4")
        for i in range(11):
            cx,cy=(.48,.5) if i==0 else rng.uniform(.14,.87,2)
            rx,ry=(.23,.16) if i==0 else rng.uniform(.014,.065,2)
            q=np.hypot((x-cx)/rx,(y-cy)/ry)
            a=np.maximum(a,np.clip((1.18-q+.48*(grain-.5))/.55,0,1)*(.65+.35*coarse))
    else:a=np.exp(-((x-.5)/.32)**2-((y-.5)/.26)**2)*(.68+.32*coarse)
    border=np.minimum(np.minimum(x,1-x)*w,np.minimum(y,1-y)*h)
    mask=np.rint(np.clip(a,0,1)*np.clip(border/2,0,1)*255).astype("u1")
    result=from_mask(kind,mask,[width_mm,height_mm],seed,tint=tint,height_mm=depth_mm)
    result["provenance"]["generator"]={"kind":kind,"widthMm":width_mm,"heightMm":height_mm,
        "longSidePx":pixels,"seed":seed,**({"text":text} if kind=="engraving" else {})}
    return result
