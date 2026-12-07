"""Author-supplied artwork mapped onto a measured surface. No semantic decisions live here."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from .agent_geometry import angular_corners, station_values
from .model import require


def png(image):
    out=BytesIO()
    image.save(out,"PNG")
    return out.getvalue()


def normalize_image(data):
    with Image.open(BytesIO(data)) as image:
        require(0<image.width<=8192 and 0<image.height<=8192,"Artwork must be 1–8192 pixels on each axis")
        return png(image.convert("RGBA"))


def pen_image(width,height,strokes):
    require(16<=width<=4096 and 16<=height<=4096 and strokes,"Invalid brush canvas or empty strokes")
    scale=2
    canvas=Image.new("RGBA",(width*scale,height*scale))
    draw=ImageDraw.Draw(canvas)
    for s in strokes:
        pts=np.asarray(s["points"],dtype=float)
        require(pts.ndim==2 and pts.shape[1]==2 and len(pts)>=2 and np.isfinite(pts).all(),
                "Each stroke needs a list of normalized XY pairs")
        xy=[tuple(p) for p in pts*[width*scale,height*scale]]
        color=ImageColor.getcolor(s["color"],"RGBA")
        if s.get("fill",False):
            require(len(pts)>=3,"A filled stroke needs three points")
            draw.polygon(xy,fill=color)
        else:
            w=float(s.get("width",.03))
            require(0<w<=1,"Pen width is a fraction of canvas height")
            draw.line(xy,fill=color,width=max(1,round(w*height*scale)),joint="curve")
    return png(canvas.resize((width,height),Image.Resampling.LANCZOS))


def raster_field(chart, mesh, field, size, corner_values=None):
    """Rasterize the original PL scalar and chart triangle index at UV texel centers in bounded batches."""
    uv=np.asarray(chart["cornerUV"],float)
    faces=np.asarray(chart["faces"],int)
    bases=np.asarray(chart["cornerWeightsPattern"])
    h=(np.einsum("fij,fj->fi",bases[np.arange(len(faces))%len(bases)],field[mesh.triangles[faces]])
       if corner_values is None else corner_values)
    xy=uv.copy()
    xy[:,:,1]=1-xy[:,:,1]
    xy=xy*size-.5
    low=np.maximum(0,np.ceil(xy.min(axis=1)-1e-9)).astype(int)
    high=np.minimum(size-1,np.floor(xy.max(axis=1)+1e-9)).astype(int)
    lengths=high-low+1
    good=np.flatnonzero(np.all(lengths>0,axis=1))
    target=np.full((size,size),np.nan,dtype=float)
    owner=np.full((size,size),-1,dtype=np.int32)
    buckets=np.ceil(np.log2(lengths[good])).astype(int)
    codes=buckets[:,0]*32+buckets[:,1]
    for code in np.unique(codes):
        ids=good[codes==code]
        w,ht=2**int(code//32),2**int(code%32)
        # Large chart triangles are processed in row strips too.
        step=max(1,300000//(w*ht))
        for start in range(0,len(ids),step):
            tri=ids[start:start+step]
            rows=max(1,min(ht,300000//(w*len(tri))))
            a,b,c=np.moveaxis(xy[tri],1,0)
            ab=b-a; ac=c-a
            det=ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
            for y0 in range(0,ht,rows):
                gy,gx=np.mgrid[y0:min(ht,y0+rows),0:w]
                xx=low[tri,0,None]+gx.ravel(); yy=low[tri,1,None]+gy.ravel()
                dx=xx-a[:,0,None]; dy=yy-a[:,1,None]
                wb=(dx*ac[:,1,None]-dy*ac[:,0,None])/det[:,None]
                wc=(ab[:,0,None]*dy-ab[:,1,None]*dx)/det[:,None]
                i,j=np.nonzero((wb>=-1e-9)&(wc>=-1e-9)&(wb+wc<=1+1e-9)&
                               (xx<=high[tri,0,None])&(yy<=high[tri,1,None]))
                f=tri[i]
                vals=h[f,0]+wb[i,j]*(h[f,1]-h[f,0])+wc[i,j]*(h[f,2]-h[f,0])
                target[yy[i,j],xx[i,j]]=vals
                owner[yy[i,j],xx[i,j]]=f
    require(np.all(owner>=0),"UV raster has uncovered interior pixels")
    return target,owner


def bake(mesh,chart,intent,art,*,size,width_fraction,base,metal,roughness,ink_metal,ink_roughness,relief=0):
    require(type(size) is int and 64<=size<=2048 and 0<width_fraction<=1,"Invalid texture size or width fraction")
    require(all(np.isfinite(n) and 0<=n<=1 for n in (metal,roughness,ink_metal,ink_roughness,relief)),
            "Material coefficients must be finite and between 0 and 1")
    brush=Image.open(BytesIO(art)).convert("RGBA")
    bounds=brush.getchannel("A").getbbox()
    require(bounds is not None,"Artwork is entirely transparent")
    source=np.asarray(brush.crop(bounds),dtype=np.float32)/255
    field=station_values(mesh.xyz,intent["axis"],intent.get("guide"))
    hs,owner=raster_field(chart,mesh,field,size)
    lo,hi=intent["limits"]
    along=(hs-lo)/(hi-lo)
    v=1-(np.arange(size)[:,None]+.5)/size
    frame=intent["report"].get("phaseFrame")
    open_strip=intent["report"].get("seamPolicy")=="open_endpoints"
    if frame and not open_strip:
        _,phi=angular_corners(mesh,np.asarray(chart["faces"]),np.asarray(chart["cornerWeightsPattern"]),field,frame)
        v,_=raster_field(chart,mesh,field,size,phi)
    if open_strip:
        v0=intent["report"]["transverseStart"];v1=intent["report"]["transverseEnd"]
        phase=v0+(v1-v0)*along
        across=v-phase
    else:
        phase=along if intent["turns"]==1 else 1-along
        across=(v-phase+.5)%1-.5
    # On an unrolled tube an offset in the circular direction has both a tangent and
    # a transverse component. Use the orthogonal stroke frame rather than shearing the image.
    length=max(float(intent["report"]["length"]),hi-lo)
    shear=1-((hi-lo)/length)**2
    sample_s=along+intent["turns"]*across*shear
    # Taper the transverse width only where a full-width brush would cross an end plane.
    usable=np.minimum(width_fraction,2*np.minimum(sample_s,1-sample_s)/max(shear,1e-12))
    inner=(along>=0)&(along<=1)&(usable>1e-9)&(np.abs(across)<=usable/2)
    rows,cols=np.nonzero(inner)
    require(len(rows)>0,"No paint pixels lie inside the requested station interval")
    x=np.clip(sample_s[inner],0,1)*(source.shape[1]-1)
    y=np.clip(.5-across[inner]/usable[inner],0,1)*(source.shape[0]-1)
    x0=x.astype(int); y0=np.clip(y.astype(int),0,source.shape[0]-1)
    x1=np.minimum(x0+1,source.shape[1]-1);y1=np.minimum(y0+1,source.shape[0]-1)
    dx=(x-x0)[:,None];dy=(y-y0)[:,None]
    tex=(1-dy)*((1-dx)*source[y0,x0]+dx*source[y0,x1])+dy*((1-dx)*source[y1,x0]+dx*source[y1,x1])
    mask=np.zeros((size,size),np.float32);mask[rows,cols]=tex[:,3]
    rgb=np.empty((size,size,3),np.uint8); rgb[:]=ImageColor.getrgb(base)
    rgb[rows,cols]=np.rint(rgb[rows,cols]*(1-tex[:,3,None])+255*tex[:,:3]*tex[:,3,None]).astype(np.uint8)
    mr=np.empty_like(rgb); mr[:,:,0]=255
    mr[:,:,1]=np.rint(255*(roughness+(ink_roughness-roughness)*mask)).astype(np.uint8)
    mr[:,:,2]=np.rint(255*(metal+(ink_metal-metal)*mask)).astype(np.uint8)
    alpha=np.rint(mask*255).astype(np.uint8)
    ink=alpha>0
    require(ink.any(),"Artwork produced no visible ink")
    result=dict(kind="surface-paint/1",size=size,widthFraction=width_fraction,
                baseColor=base,metallic=metal,roughness=roughness,inkMetallic=ink_metal,
                inkRoughness=ink_roughness,relief=relief,inkPixels=int(ink.sum()),
                inkStationRange=[float(hs[ink].min()),float(hs[ink].max())],
                albedo=png(Image.fromarray(rgb)),metalRough=png(Image.fromarray(mr)),
                mask=png(Image.fromarray(alpha)),artwork=art)
    if open_strip:result["openSeam"]=True
    if relief:
        grad_y=np.gradient(mask,axis=0) if open_strip else (np.roll(mask,-1,axis=0)-np.roll(mask,1,axis=0))*.5
        normal=np.stack((-np.gradient(mask,axis=1)*relief,grad_y*relief,np.ones_like(mask)),axis=-1)
        normal/=np.linalg.norm(normal,axis=2,keepdims=True)
        result["normal"]=png(Image.fromarray(np.rint((normal+1)*127.5).astype(np.uint8)))
    return result


def ink_area_by_face(mesh,chart,intent,paint):
    """Alpha-weighted physical surface area of the exported texels, grouped by original face."""
    size=paint["size"]
    density=np.asarray(Image.open(BytesIO(paint["mask"])).convert("L"),dtype=np.float64)/255
    require(density.shape==(size,size),"Mask size differs from its record")
    field=station_values(mesh.xyz,intent["axis"],intent.get("guide"))
    values,owners=raster_field(chart,mesh,field,size)
    faces=np.asarray(chart["faces"],dtype=int)
    bases=np.asarray(chart["cornerWeightsPattern"])
    xyz=np.einsum("fij,fjk->fik",bases[np.arange(len(faces))%len(bases)],mesh.xyz[mesh.triangles[faces]])
    uv=np.asarray(chart["cornerUV"])
    p,q=np.moveaxis(uv[:,1:]-uv[:,:1],1,0)
    det=np.abs(p[:,0]*q[:,1]-p[:,1]*q[:,0])
    areas=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)
    colored=np.bincount(owners.ravel(),weights=density.ravel(),minlength=len(faces))
    result=np.bincount(faces,weights=colored*areas/(det*size*size),minlength=len(mesh.triangles))
    active=density>0
    return result,[float(values[active].min()),float(values[active].max())]
