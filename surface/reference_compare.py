"""Compare an attached reference with the current model without editing the asset."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

from .asset import is_paint
from .material_preview import render
from .model import SurfaceError, require


LAYOUTS = ("side_by_side","overlay","silhouette")
SURFACES = ("clay","pbr","albedo","roughness","metallic","normal","ao")
REFERENCE_ONLY = (24,151,169)
MODEL_ONLY = (219,127,49)
SHARED = (205,213,214)
BACKGROUND = "#22292f"


def source_image(raw, crop, size):
    try:
        with Image.open(BytesIO(raw)) as opened:
            require(1<=opened.width<=8192 and 1<=opened.height<=8192,"Reference images must be 1–8192 pixels on each axis")
            image=ImageOps.exif_transpose(opened).convert("RGBA")
    except Image.DecompressionBombError as exc:
        raise SurfaceError("Reference images must be 1–8192 pixels on each axis") from exc
    full_size=image.size
    if crop is not None:
        box=np.asarray(crop,float)
        require(box.shape==(4,) and np.isfinite(box).all() and (box>=0).all() and (box<=1).all()
                and (box[2:]>box[:2]).all(),"Crop is [left,top,right,bottom] in normalized image coordinates")
        pixels=np.rint(box*np.tile(image.size,2)).astype(int)
        require((pixels[2:]>pixels[:2]).all(),"The reference crop is smaller than one pixel")
        image=image.crop(tuple(pixels))
    lo,hi=image.getchannel("A").getextrema()
    foreground_known=lo<128<=hi
    image=ImageOps.contain(image,(size,size),Image.Resampling.LANCZOS)
    fit=Image.new("RGBA",(size,size))
    fit.paste(image,((size-image.width)//2,(size-image.height)//2))
    return fit,foreground_known,list(full_size)


def comparison(mesh, raw, *, paint=None, region=None, eye=(1,.6,1.3), up=(0,1,0), size=512, layout="side_by_side",
               surface=None, projection="orthographic", fov=38, zoom=1., offset=(0,0), crop=None,
               opacity=.50, lighting="neutral", isolate=False,camera_position=None):
    require(layout in LAYOUTS,"Choose side_by_side, overlay or silhouette")
    require(.0<=opacity<=1.,"Overlay opacity must be 0–1")
    require(type(size) is int and 96<=size<=1024,"Preview resolution must be 96–1024")
    ref,has_mask,source_size=source_image(raw,crop,size)
    require(layout!="silhouette" or has_mask,"Silhouette comparison needs a transparent reference with a visible foreground")
    value=mesh.records.get(paint,{}).get("value")
    require(paint is None or is_paint(value),"Choose an existing baked material")
    surface=surface or ("pbr" if value is not None else "clay")
    require(surface in SURFACES,"Unknown comparison surface mode")
    require(surface=="clay" or value is not None,"Choose a baked material or switch to clay")
    selection=mesh.records.get(region,{}).get("value")
    require(region is None or isinstance(selection,dict) and selection.get("kind")=="surface-region/1",
            "Choose a named surface region")
    model=render(mesh,value,eye,up,size,surface,selection,projection=projection,
                 fov=fov,zoom=zoom,offset=offset,lighting=lighting,alpha=True,include_context=True,isolate=isolate,
                 camera_position=camera_position)
    model_mask=np.asarray(model.getchannel("A"))>=128
    ref_mask=np.asarray(ref.getchannel("A"))>=128 if has_mask else None
    touches=lambda mask:bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
    report=dict(layout=layout, surface=surface, paint=paint, region=region, isolate=isolate,
                referenceSize=source_size, canvasSize=size, projection=projection, fovDegrees=fov,
                eye=list(eye), up=list(up), cameraPosition=camera_position,
                zoom=zoom, offset=list(offset), crop=crop, opacity=opacity, lighting=lighting,
                modelVisible=bool(model_mask.any()), modelClippedAtCanvas=touches(model_mask),
                referenceHasForegroundAlpha=has_mask)
    if has_mask:
        intersection=int((model_mask&ref_mask).sum())
        union=int((model_mask|ref_mask).sum())
        count=int(ref_mask.sum())
        if count:
            report["silhouette"]={"intersectionOverUnion":intersection/union,"referenceCoverage":intersection/count,
                                  "intersectionPixels":intersection,"unionPixels":union,
                                  "referenceClippedAtCanvas":touches(ref_mask)}
    if layout=="silhouette":
        image=np.zeros((size,size,3),dtype=np.uint8)
        image[:]=[34,41,47]
        image[ref_mask]=REFERENCE_ONLY;image[model_mask]=MODEL_ONLY
        image[ref_mask & model_mask]=SHARED
        report["legend"]={"cyan":"reference only","orange":"model only","light gray":"intersection"}
        return Image.fromarray(image),report
    background=Image.new("RGBA",(size,size),BACKGROUND)
    ref_panel=Image.alpha_composite(background,ref)
    if layout=="overlay":
        model.putalpha(model.getchannel("A").point([round(i*opacity) for i in range(256)]))
        return Image.alpha_composite(ref_panel,model).convert("RGB"),report
    gutter=max(4,size//80)
    pair=Image.new("RGB",(size*2+gutter,size),"#46535d")
    pair.paste(ref_panel,(0,0))
    pair.paste(Image.alpha_composite(background,model),(size+gutter,0))
    report["panels"]=["reference","model"]
    return pair,report
