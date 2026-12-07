"""Compare photographic regions and evaluate roughness candidates under repeatable light."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import gaussian_filter

from .material_preview import _light
from .material_sample import FULL, channels, decode, image_from, luminance, rectify, tune
from .model import require


def roughness_trials(sample, values=None):
    r = sample["params"]["roughness"]
    if values is None:
        values = sorted({round(max(0.,r-.16),4), r, round(min(1.,r+.16),4)})
    require(isinstance(values,(list,tuple)) and 1 <= len(values) <= 5 and
            all(type(v) in (int,float) and np.isfinite(v) and 0<=v<=1 for v in values), "Choose 1–5 roughness values in [0,1]")
    return list(values)


def lab(rgb):
    xyz = decode(rgb) @ np.array([[.4124564,.2126729,.0193339],[.3575761,.7151522,.1191920],[.1804375,.0721750,.9503041]])
    xyz /= [.95047,1.,1.08883]
    f = np.where(xyz > (6/29)**3,np.cbrt(xyz), xyz/(3*(6/29)**2)+4/29)
    return np.stack((116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])),axis=-1)


def metrics(ref, result, labels):
    regions = {}
    for name, valid in (("intact",(labels==0)|(labels==4)), ("wear",labels==1)):
        if not valid.any():
            continue
        items = []
        midpoints = []
        for im in (ref,result):
            values = np.asarray(im.convert("RGB"),dtype="f4")/255.
            mid = np.median(values[valid],axis=0)
            midpoints.append(lab(mid))
            gray = luminance(values)*255
            light = gray[valid]
            # Avoid boundaries of excluded material introducing phantom texture contrast.
            w = gaussian_filter(valid.astype("f4"), 1.5)
            filtered = gaussian_filter(np.where(valid,gray,0.), 1.5)/np.maximum(w,1e-6)
            items.append({"medianRGB":np.rint(mid*255).astype(int).tolist(),
                          "medianLuma":round(float(np.median(light)),2),
                          "lumaP10P90":np.percentile(light,[10,90]).round(2).tolist(),
                          "fineContrast":round(float(np.mean(abs(gray[valid]-filtered[valid]))),3)})
        regions[name] = {"pixels":int(valid.sum()), "reference":items[0], "candidate":items[1],
                         "medianColorDeltaE76":round(float(np.linalg.norm(midpoints[0]-midpoints[1])),2)}
    return regions


def _font(size):
    for filename in ("C:/Windows/Fonts/msyh.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(filename,size)
        except OSError:
            continue
    return ImageFont.load_default()


def contact_sheet(columns, width=235, height=160):
    rows = len(columns[0][1])
    pad = 12
    canvas = Image.new("RGB",(pad+(width+pad)*len(columns), (height+35)*rows+39), "#242d31")
    draw = ImageDraw.Draw(canvas)
    font = _font(16)
    for col,(heading,panels) in enumerate(columns):
        x = pad+col*(width+pad)
        draw.text((x,7),heading,font=font,fill="#f0f4ef")
        for row,(caption,img) in enumerate(panels):
            y = 36+row*(height+35)
            tile = ImageOps.contain(img.convert("RGB"),(width,height),Image.Resampling.LANCZOS)
            canvas.paste(tile,(x+(width-tile.width)//2,y+(height-tile.height)//2))
            draw.text((x,y+height+3),caption,font=font,fill="#cedad7")
    return canvas


def illuminated(fields, lighting):
    h,w = fields.shape[:2]
    n = np.dstack((fields[:,:,5:7],np.ones((h,w)))).reshape(-1,3)
    n /= np.linalg.norm(n,axis=1,keepdims=True)
    values = fields.reshape(-1,7)
    color = _light(values[:,:3],n,np.array([0.,0.,1.]),np.array([1.,0.,0.]),np.array([0.,1.,0.]),
                   values[:,3:4],values[:,4:5],np.ones((len(values),1)),lighting)
    return Image.fromarray(np.rint(color.reshape(h,w,3)*255).clip(0,255).astype("u1"))


def source_panels(sample):
    photo = image_from(sample["media"]["reference"]).convert("RGB")
    zones = np.asarray(image_from(sample["media"]["zones"]))
    overlay = np.array(photo)
    for index,color in ((1,[245,162,71]),(2,[71,140,221]),(3,[230,125,181]),(4,[61,197,145])):
        overlay[zones==index] = .49*overlay[zones==index]+.51*np.array(color)
    return photo, zones, ("参考样本",[("原始取样",photo),("区域标记",Image.fromarray(overlay))])


def compare_capture(sample, raw, quad=FULL):
    photo,zones,_ = source_panels(sample)
    image = image_from(raw).convert("RGB")
    aligned = rectify(image,quad,photo.size)
    report = {"referenceDigest":sample["digest"],"candidateQuad":quad,"candidateSize":list(image.size),
              "regions":metrics(photo,aligned,zones),"measurement":"display-referred sRGB, D65, Delta E 1976 of median colors"}
    return contact_sheet([("参考",[("取样区域",photo)]),("对比图",[("校正后的同一区域",aligned)])],320,220),report


def review(sample, candidates=None):
    trials = roughness_trials(sample,candidates)
    photo,zones,first = source_panels(sample)
    cols = [first]
    stats = []
    for r in trials:
        _,full = channels(tune(sample,{"roughness":r}))
        # Work at display resolution instead of shading an entire 2K source per tile.
        step = max(1,int(np.ceil(max(full.shape[:2])/440)))
        fields = full[::step,::step]
        neutral = illuminated(fields,"neutral")
        side = illuminated(fields,"side")
        cols.append((f"粗糙度 {r:.2f}",[("中性光",neutral),("侧光",side)]))
        stats.append({"roughness":r,"neutral":metrics(photo.resize(neutral.size),neutral,zones[::step,::step])})
    return contact_sheet(cols), {"renderer":"Surface Studio","referenceDigest":sample["digest"],
                                "candidates":stats,"lighting":["neutral","side"],"sizeMm":sample["sizeMm"]}
