"""Small CPU inspection renderer for agents and desktops, using actual baked textures and occluding mesh."""
from io import BytesIO

import numpy as np
from PIL import Image

from .model import require
from .prop_geometry import geometry
from .sections import direction
from .material_sample import decode
from .pbr_light import shade_linear


def _sample(raw,uv,mode,linear_color=False):
    with Image.open(BytesIO(raw)) as im:image=np.asarray(im.convert(mode))
    h,w=image.shape[:2];xy=np.clip(uv*[w,h]-.5,[0,0],[w-1,h-1]);lo=np.floor(xy).astype(int)
    x,y=lo.T;u,v=(xy-lo).T;xn=np.minimum(x+1,w-1);yn=np.minimum(y+1,h-1)
    if image.ndim==3:u=u[:,None];v=v[:,None]
    def read(y,x):
        value=image[y,x]/255.
        return decode(value) if linear_color else value
    return (1-v)*((1-u)*read(y,x)+u*read(y,xn))+v*((1-u)*read(yn,x)+u*read(yn,xn))


def _unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def _light(base,n,view,right,up,rough,metal,ao,lighting):
    return shade_linear(decode(base),n,view,rough,metal,ao,n,np.zeros((len(n),2)),lighting)


def _clip_camera_triangle(points, near):
    clipped = []
    for i in range(3):
        a,b = points[i-1],points[i]
        va,vb = np.eye(3)[i-1],np.eye(3)[i]
        inside_a,inside_b = a[2]>=near,b[2]>=near
        if inside_a != inside_b:
            weight = (near-a[2])/(b[2]-a[2])
            at = a+weight*(b-a)
            at[2] = near
            clipped.append((at,va+weight*(vb-va)))
        if inside_b:
            clipped.append((b,vb))
    for i in range(1,len(clipped)-1):
        corners,weights=zip(clipped[0],clipped[i],clipped[i+1])
        yield np.array(corners),np.array(weights)


def _visible(points,target,active,size,projection,fov,zoom,offset,camera):
    center=(target.max((0,1))+target.min((0,1)))/2
    points=points-center
    target=target-center
    span=max(np.ptp(target[:,:,0]),np.ptp(target[:,:,1]),1e-12)
    middle=size*(.5+np.asarray(offset))-.5
    perspective=projection=="perspective"
    if perspective:
        slope=np.tan(np.deg2rad(fov/2))
        near=max(span,np.ptp(target[:,:,2]),1e-12)*1e-5
        if camera is None:
            front=np.max(target[:,:,2]+np.max(abs(target[:,:,:2]),axis=2)/(.88*slope))+2*near
        else:
            positioned=camera-center
            points[:,:,:2]-=positioned[:2]
            front=positioned[2]
        points[:,:,2]=front-points[:,:,2]
        scale=size*.5*zoom/slope
    else:
        scale=size*.88*zoom/span
    depth=np.full((size,size),-np.inf)
    owner=np.full((size,size),-1,int)
    weights=np.zeros((size,size,3))

    def draw(i,p,screen,lo,hi,basis=None):
        a,b,c=screen
        ab=b-a;ac=c-a;det=ab[0]*ac[1]-ab[1]*ac[0]
        if abs(det)<1e-10 or np.any(lo>hi):return
        x0,y0=lo;x1,y1=hi;y,x=np.mgrid[y0:y1+1,x0:x1+1]
        u=((x-a[0])*ac[1]-(y-a[1])*ac[0])/det
        v=(ab[0]*(y-a[1])-ab[1]*(x-a[0]))/det
        a0=1-u-v
        if perspective:
            z=a0/p[0,2]+u/p[1,2]+v/p[2,2]
        else:
            z=a0*p[0,2]+u*p[1,2]+v*p[2,2]
        hit=(u>=0)&(v>=0)&(a0>=-1e-10)&(z>depth[y,x])
        iy,ix=y[hit],x[hit]
        bary=np.column_stack((a0[hit],u[hit],v[hit]))
        if perspective:bary=bary/p[:,2]/z[hit,None]
        if basis is not None:bary=bary@basis
        owner[iy,ix]=i;weights[iy,ix]=bary;depth[iy,ix]=z[hit]

    def bounds(screen):
        # Clamp to a small range before integer conversion even for a grazing clipped face.
        clipped=np.clip(screen,-size-1,size*2)
        lo=np.maximum(0,np.ceil(clipped.min(axis=-2)).astype(int))
        hi=np.minimum(size-1,np.floor(clipped.max(axis=-2)).astype(int))
        return lo,hi

    whole=active if not perspective else active & np.all(points[:,:,2]>=near,axis=1)
    rows=np.flatnonzero(whole)
    p=points[rows]
    screen=(p[:,:,:2]/p[:,:,2,None] if perspective else p[:,:,:2])*scale+middle
    lo,hi=bounds(screen)
    for j in np.flatnonzero(np.all(lo<=hi,axis=1)):
        draw(rows[j],p[j],screen[j],lo[j],hi[j])
    if perspective:
        partial = active & ~whole & np.any(points[:,:,2]>=near,axis=1)
        for i in np.flatnonzero(partial):
            for p,bary in _clip_camera_triangle(points[i],near):
                xy=p[:,:2]/p[:,2,None]*scale+middle
                draw(i,p,xy,*bounds(xy),bary)
    y,x=np.where(owner>=0)
    return y,x,owner[y,x],weights[y,x]


def _painted_pixels(mesh,paint,g,at,faces,rows,w,eye,right,up,mode,layer,lighting):
    uv=np.einsum("ni,nij->nj",w,at["cornerUV"][rows]);uv[:,1]=1-uv[:,1]
    mr=_sample(paint["metalRough"],uv,"RGB")
    if mode in ("ao","roughness","metallic"):
        shade=np.repeat(mr[:,[("ao","roughness","metallic").index(mode)]],3,axis=1)
    elif mode in ("clearcoat","coatRoughness"):
        film=_sample(paint["clearcoat"],uv,"RGB") if "clearcoat" in paint else np.zeros((len(uv),3))
        shade=np.repeat(film[:,[0 if mode=="clearcoat" else 1]],3,axis=1)
    elif mode in ("wear","layer"):
        raw=paint["layerMasks"][layer] if mode=="layer" else paint["wearMask"]
        mask=_sample(raw,uv,"L")[:,None];base=_sample(paint["albedo"],uv,"RGB").mean(1)[:,None]
        shade=np.clip(base*.42+.07,0,1)*(1-mask)+np.array([1,.57,.13])*mask
    elif mode in ("albedo","normal"):shade=_sample(paint[mode],uv,"RGB")
    else:
        require(mode=="pbr","Unknown preview mode")
        if "normal" in paint:
            from .export import bake_chart
            from .tangents import corner_frames,interpolated
            cn,ct=corner_frames(bake_chart(mesh,paint["chart"],True))
            tangent,bit,front_n=interpolated(cn,ct,rows,w)
            facing=np.where((front_n@eye)[:,None]<0,-1.,1.)
            coat_n=front_n*facing
            norm=_sample(paint["normal"],uv,"RGB")*2-1
            n=_unit(tangent*norm[:,:1]+bit*norm[:,1:2]+front_n*norm[:,2:])*facing
        else:
            n=g["normals"][faces[rows]]
            n=np.where(((n@eye)<0)[:,None],-n,n)
            coat_n=n
        film=_sample(paint["clearcoat"],uv,"RGB")[:,:2] if "clearcoat" in paint else np.zeros((len(n),2))
        shade=shade_linear(_sample(paint["albedo"],uv,"RGB",linear_color=True),n,eye,mr[:,1:2],mr[:,2:],mr[:,:1],coat_n,film,lighting)
    return shade


def render(mesh,paint,eye,up,size=512,mode="pbr",region=None,layer=None, *, projection="orthographic",
           fov=38,zoom=1,offset=(0,0),lighting="studio",alpha=False,include_context=False,isolate=False,
           camera_position=None):
    require(type(size) is int and 96<=size<=1024,"Preview resolution must be 96–1024")
    require(projection in ("orthographic","perspective"),"Choose orthographic or perspective")
    require(lighting in ("studio","neutral","side"),"Choose studio, neutral or side lighting")
    require(10<=fov<=100 and .1<=zoom<=8,"Field of view must be 10–100 degrees and zoom .1–8")
    offset=np.asarray(offset,float)
    require(offset.shape==(2,) and np.isfinite(offset).all() and (abs(offset)<=2).all(),"Offset must be [x,y] within ±2 canvas widths")
    eye=direction(eye);right=direction(np.cross(direction(up),eye));up=direction(np.cross(eye,right))
    g=geometry(mesh)
    at=None
    if paint is None or mode=="clay":
        require(mode in ("pbr","clay"),"Choose a material to inspect its data channels")
        faces=np.arange(len(mesh.triangles))
        tri=g["corners"]
        textured=0
    else:
        from .asset import chart_digest
        at=mesh.records[paint["chart"]]["value"]
        require(chart_digest(at)==paint["chartDigest"],"The selected material was baked with a different atlas")
        faces=at["faces"];textured=len(faces);tri=g["corners"][faces].copy()
        refined=at.get("refinedRows",[])
        if len(refined):tri[refined]=at["cornerBarycentric"]@tri[refined]
        if include_context:
            rest=np.setdiff1d(np.arange(len(mesh.triangles)),faces)
            faces=np.concatenate((faces,rest));tri=np.concatenate((tri,g["corners"][rest]))
    frame=np.stack((right,-up,eye),axis=1)
    points=(tri-mesh.xyz[0])@frame
    camera=None
    if camera_position is not None:
        origin=np.asarray(camera_position,float)
        require(projection=="perspective" and origin.shape==(3,) and np.isfinite(origin).all(),
                "An explicit camera position is a finite model-space point for perspective projection")
        camera=(origin-mesh.xyz[0])@frame
    selected=np.ones(len(faces),bool) if region is None else np.isin(faces,region["faces"])
    require(selected.any(),"No preview surface in this region")
    active=selected if isolate else np.ones(len(faces),bool)
    y,x,rows,w=_visible(points,points[selected],active,size,projection,fov,zoom,offset,camera)
    bg=np.linspace(.22,.13,size)[:,None,None]*np.ones((1,size,3))
    shade=np.empty((len(rows),3))
    use=rows<textured
    if use.any():
        shade[use]=_painted_pixels(mesh,paint,g,at,faces,rows[use],w[use],eye,right,up,mode,layer,lighting)
    if (~use).any():
        n=g["normals"][faces[rows[~use]]]
        n=np.where(((n@eye)<0)[:,None],-n,n)
        count=len(n)
        shade[~use]=_light(np.tile([.64,.65,.64],(count,1)),n,eye,right,up,np.full((count,1),.57),
                          np.zeros((count,1)),np.ones((count,1)),lighting)
    bg[y,x]=shade
    rgb=np.rint(bg*255).clip(0,255).astype("u1")
    if not alpha:return Image.fromarray(rgb)
    mask=np.zeros((size,size),np.uint8);mask[y,x]=255
    return Image.fromarray(np.dstack((rgb,mask)))
