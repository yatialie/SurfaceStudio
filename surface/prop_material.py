"""Bake model-selected layers in physical object coordinates, independently of UV seams."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageColor
from scipy.ndimage import distance_transform_edt

from .asset import chart_digest
from .material import png
from .model import require
from .prop_geometry import frame, geometry, millimetres
from .sections import direction
from .topology import Patch


def atlas_samples(atlas):
    size=atlas["resolution"];uv=atlas["cornerUV"].copy()
    uv[:,:,1]=1-uv[:,:,1]; uv=uv*size-.5
    chunks=[];count=0
    for row,tri in enumerate(uv):
        lo=np.maximum(0,np.ceil(tri.min(0)-1e-9).astype(int));hi=np.minimum(size-1,np.floor(tri.max(0)+1e-9).astype(int))
        if (lo>hi).any():continue
        a,b,c=tri;ab=b-a;ac=c-a;det=ab[0]*ac[1]-ab[1]*ac[0]
        step=max(1,65536//(hi[0]-lo[0]+1))
        for start in range(lo[1],hi[1]+1,step):
            yy,xx=np.mgrid[start:min(start+step,hi[1]+1),lo[0]:hi[0]+1]
            dx=xx-a[0];dy=yy-a[1]
            u=(dx*ac[1]-dy*ac[0])/det;v=(ab[0]*dy-ab[1]*dx)/det
            valid=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9);n=int(valid.sum())
            if not n:continue
            chunks.append((yy[valid],xx[valid],np.full(n,row,int),u[valid],v[valid]));count+=n
            if count>=60000:
                yield tuple(np.concatenate(values) for values in zip(*chunks))
                chunks=[];count=0
    if chunks:yield tuple(np.concatenate(values) for values in zip(*chunks))


def noise(x,y,z):
    """Smooth reproducible value noise in material space."""
    x,y,z=np.broadcast_arrays(x,y,z)
    ix=np.floor(x);iy=np.floor(y);iz=np.floor(z)
    fx=x-ix;fy=y-iy;fz=z-iz
    fx=fx*fx*(3-2*fx);fy=fy*fy*(3-2*fy);fz=fz*fz*(3-2*fz)
    out=np.zeros_like(x)
    for i in (0,1):
        for j in (0,1):
            for k in (0,1):
                rnd=np.sin((ix+i)*12.9898+(iy+j)*78.233+(iz+k)*39.425)*43758.5453
                out+=(rnd-np.floor(rnd))*(fx if i else 1-fx)*(fy if j else 1-fy)*(fz if k else 1-fz)
    return out


def wood_field(local):
    x,y,z=local.T
    broad=noise(x/165,y/44,z/50)
    grain=noise(x/48,y/2.1,z/2.5)
    radius=np.sqrt((y+15*broad)**2+.64*(z+10*broad)**2)
    rings=(.5+.5*np.cos(radius*1.9+3.5*broad))**4
    pores=np.maximum(0.,.38-grain)*2
    value=.82+.36*broad+.18*(grain-.5)-.17*rings-.25*pores
    return value,.04*grain-.018*rings-.045*pores


def ribbon_coords(mesh,route,points):
    right=np.asarray(route["axis"]);scale=millimetres(mesh)
    lateral=points@right-route["station"];flat=points-lateral[:,None]*right
    dist=np.full(len(points),np.inf);along=np.zeros(len(points));zones=np.zeros(len(points),int)
    valid=np.zeros(len(points),bool)
    segments=route["segments"]
    for i,s in enumerate(segments):
        corners=mesh.xyz[mesh.triangles[s["face"]]]
        a=np.asarray(s["a"])@corners;b=np.asarray(s["b"])@corners;ab=b-a
        t=((flat-a)@ab)/(ab@ab);nearest=a+np.clip(t,0,1)[:,None]*ab
        d=np.linalg.norm(flat-nearest,axis=1);keep=d<dist
        dist[keep]=d[keep];along[keep]=(s["s0"]+t[keep]*(s["s1"]-s["s0"]))*scale
        valid[keep]=((t[keep]>=-1e-8) if i==0 else True)&((t[keep]<=1+1e-8) if i==len(segments)-1 else True)
        zones[keep]={"top":0,"bevel":1,"front":2}[s["zone"]]
    valid&=(dist*scale<=max(.18,route["edgeProfileMismatchMm"]+.12))&(abs(lateral)*scale<=route["widthMm"]/2)
    return along,lateral*scale,zones,valid


def bake_prop(mesh,atlas,route,target,layers,art,style):
    require(atlas.get("kind") in ("surface-atlas/1","surface-atlas/2")
            and np.array_equal(np.unique(atlas["faces"]),np.arange(len(mesh.triangles))),"A full object atlas is required")
    size=atlas["resolution"];require(size<=4096,"PBR bake supports up to 4096 pixels per side")
    g=geometry(mesh);scale=millimetres(mesh)
    if route is not None or "up" in style:
        axes_from=style if "up" in style else route
        right,up,front=frame(axes_from["up"],axes_from["front"])
    else:
        seed=int(np.argmax(np.round(g["area"]/g["area"].max(),11)))
        edges=np.roll(g["corners"][seed],-1,axis=0)-g["corners"][seed]
        length=np.linalg.norm(edges,axis=1)
        right,up,front=frame(g["normals"][seed],edges[np.argmax(np.round(length/length.max(),11))])
    axes=np.stack([right,up,front],axis=1)
    industrial=None;panel=route is not None and route.get("kind")=="panel-print/1"
    if "finishes" in style:
        from .industrial import Finishes
        industrial=Finishes(style["finishes"],style["default"],layers,len(mesh.triangles),axes)
        base=next(r for r in industrial.items if r["name"]==style["default"])
        base_color=base["color"];base_rough=base["roughness"]
    else:
        base_color=style["wood"];base_rough=style["roughness"]
        wood=np.array(ImageColor.getrgb(base_color));brass=np.array(ImageColor.getrgb(style["brass"]))
    gold=np.array(ImageColor.getrgb(style.get("inlay","#dbad54")));repeat=style.get("repeat_mm",1)
    require(repeat>0 and 0<base_rough<=1,"Invalid motif repeat or material roughness")
    roles=np.zeros(len(mesh.triangles),np.int8)
    grain_frames=[];grain_ids=np.full(len(roles),-1,int)
    for layer in (() if industrial else layers):
        faces,material=layer[:2]
        require(material in ("wood","brass","iron","lacquer"),"Unknown material")
        roles[faces]={"wood":0,"brass":1,"iron":2,"lacquer":3}[material]
        if len(layer)>2 and layer[2] is not None:
            require(material=="wood","Grain direction applies to wood")
            longitudinal=direction(layer[2]);helper=up if abs(longitudinal@up)<.9 else front
            across=direction(np.cross(helper,longitudinal));radial=direction(np.cross(longitudinal,across))
            grain_ids[faces]=len(grain_frames);grain_frames.append(np.stack((longitudinal,across,radial),axis=1))
    targetMask=np.zeros(len(roles),bool)
    if panel:
        require(target is not None and art is not None and np.isin(route["faces"],target["faces"]).all(),
                "Panel does not belong to the named target")
        targetMask[route["faces"]]=True
    elif route is not None:
        require(target is not None and art is not None,"A decorated material needs a surface and artwork")
        ribbon_right=np.asarray(route["axis"])
        targetMask[target["faces"]]=True
        transverse=g["corners"]@ribbon_right-route["station"];half=route["widthMm"]/(scale*2)
        belt=Patch(mesh,np.flatnonzero(targetMask&(transverse.min(1)<=half)&(transverse.max(1)>=-half)))
        seed=[s["face"] for s in route["segments"]]
        used=np.unique(belt.parts[1][np.isin(belt.faces,seed)])
        if "contact" in route:
            require(len(used)==2 and set(g["component"][seed])==set(route["contact"]["components"]),
                    "Inconsistent certified surface contact")
        else:require(len(used)==1,"The decoration crosses distinct surfaces")
        targetMask[:]=False;targetMask[belt.faces[np.isin(belt.parts[1],used)]]=True
    cell_xyz=g["corners"][atlas["faces"]]
    refined=atlas.get("refinedRows",[])
    if len(refined):cell_xyz[refined]=np.asarray(atlas["cornerBarycentric"])@cell_xyz[refined]
    # Use one physically continuous volume per piece. Its longest local axis is the grain axis.
    comp=g["component"];n=int(comp.max())+1
    local=g["corners"]@axes*scale
    lo=np.full((n,3),np.inf);hi=-lo.copy()
    np.minimum.at(lo,comp,local.min(axis=1));np.maximum.at(hi,comp,local.max(axis=1))
    axis=(hi-lo).argmax(1);seeds=(np.arange(n)*.61803398875%1)*57
    albedo=np.zeros((size,size,3),np.uint8);mr=np.zeros_like(albedo);mr[:,:,0]=255
    height=np.zeros((size,size),np.float32);mask=np.zeros((size,size),np.uint8)
    owner=np.full((size,size),-1,np.int32)
    brush=np.asarray(Image.open(BytesIO(art)).convert("RGBA"),float)/255 if route is not None else None
    if panel:
        brush[:,:,:3]*=brush[:,:,3:4]
        from .panel import print_coordinates
    areaCounts=np.zeros(3,int);span=[np.inf,-np.inf]
    def shade(yy,xx,rows,u,v):
        faces=atlas["faces"][rows];tri=cell_xyz[rows]
        points=tri[:,0]+u[:,None]*(tri[:,1]-tri[:,0])+v[:,None]*(tri[:,2]-tri[:,0])
        piece=comp[faces];obj=points@axes*scale-(hi[piece]+lo[piece])*.5
        if industrial:
            color,metal,rough,h=industrial.shade(faces,obj@axes.T)
        else:
            order=(axis[piece,None]+np.arange(3))%3
            p=np.take_along_axis(obj,order,axis=1)
            for i,basis in enumerate(grain_frames):
                active=grain_ids[faces]==i
                if active.any():p[active]=obj[active]@axes.T@basis
            p[:,1]+=83+seeds[piece];p[:,2]+=108-seeds[piece]
            value,h=wood_field(p)
            color=np.clip(wood[None,:]*value[:,None]*[1.035,1,.96],0,255)
            metal=np.zeros(len(rows));rough=np.clip(style["roughness"]+(1-value)*.25,.05,.95)
            for role,tint,baseMetal,baseRough in ((1,brass,.9,.31),(2,[62,68,72],.85,.43),(3,[53,59,57],.05,.40)):
                active=roles[faces]==role
                if active.any():
                    patina=noise(*(p[active]/12).T)
                    color[active]=np.asarray(tint)*(.86+.20*patina[:,None])
                    metal[active]=baseMetal;rough[active]=baseRough+patina*.13;h[active]=patina*.007
        slots=np.flatnonzero(targetMask[faces]) if route is not None else []
        if panel and len(slots):
            x,y,inside=print_coordinates(points[slots],route,scale);slots=slots[inside]
            xy=np.column_stack([x[inside]*(brush.shape[1]-1),y[inside]*(brush.shape[0]-1)])
            sample_lo=np.floor(xy).astype(int);dx,dy=(xy-sample_lo).T[:, :, None];bx,by=sample_lo.T
            xn=np.minimum(bx+1,brush.shape[1]-1);yn=np.minimum(by+1,brush.shape[0]-1)
            sample=(1-dy)*((1-dx)*brush[by,bx]+dx*brush[by,xn])+dy*((1-dx)*brush[yn,bx]+dx*brush[yn,xn])
            alpha=sample[:,3]
            color[slots]=color[slots]*(1-alpha[:,None])+sample[:,:3]*255
            metal[slots]*=1-alpha
            rough[slots]=rough[slots]*(1-alpha)+style.get("inkRoughness",.48)*alpha
            h[slots]+=.012*alpha
            mask[yy[slots],xx[slots]]=np.rint(alpha*255).astype(np.uint8)
            areaCounts[0]+=int(np.count_nonzero(alpha>.35))
        elif not panel and len(slots):
            slots=slots[abs(points[slots]@ribbon_right-route["station"])*scale<=route["widthMm"]/2]
            along,across,zones,valid=ribbon_coords(mesh,route,points[slots])
            slots=slots[valid];along=along[valid];across=across[valid];zones=zones[valid]
            if len(slots):
                tx=(along/repeat%1)*(brush.shape[1]-1);ty=(.5-across/route["widthMm"])*(brush.shape[0]-1)
                bx=tx.astype(int);by=np.clip(ty.astype(int),0,brush.shape[0]-1)
                wx=(tx-bx)[:,None];wy=(ty-by)[:,None];xn=np.minimum(bx+1,brush.shape[1]-1);yn=np.minimum(by+1,brush.shape[0]-1)
                ink=(1-wy)*((1-wx)*brush[by,bx]+wx*brush[by,xn])+wy*((1-wx)*brush[yn,bx]+wx*brush[yn,xn])
                # Continuous fine outer rails frame the model-authored repeating figure.
                rails=np.abs(across)>=route["widthMm"]*.32
                alpha=np.maximum(ink[:,3],rails);tone=ink[:,:3]*255;tone[rails]=gold
                color[slots]=color[slots]*(1-alpha[:,None])+tone*alpha[:,None]
                metal[slots]=(1-alpha)*metal[slots]+alpha*.95;rough[slots]=(1-alpha)*rough[slots]+alpha*.32
                h[slots]+=.065*alpha
                mask[yy[slots],xx[slots]]=np.rint(alpha*255).astype(np.uint8)
                active=alpha>.35
                areaCounts[:]+=np.bincount(zones[active],minlength=3)
                if active.any():
                    span[0]=min(span[0],across[active].min());span[1]=max(span[1],across[active].max())
        albedo[yy,xx]=np.rint(color).clip(0,255).astype(np.uint8)
        mr[yy,xx,1]=np.rint(rough*255);mr[yy,xx,2]=np.rint(metal*255)
        height[yy,xx]=h;owner[yy,xx]=atlas["island"][rows]
    for batch in atlas_samples(atlas):shade(*batch)
    # Pad each island from its own surface samples to its reserved rectangle, including narrow subpixel islands.
    uv=atlas["cornerUV"].copy();uv[:,:,1]=1-uv[:,:,1];uv*=size
    order=np.argsort(atlas["island"],kind="stable");padding=atlas["gutterPx"]
    tiny=0
    for rows in np.split(order,np.cumsum(np.bincount(atlas["island"]))[:-1]):
        i=atlas["island"][rows[0]];poly=uv[rows]
        x0,y0=np.maximum(0,np.floor(poly.min(axis=(0,1))).astype(int)-padding)
        x1,y1=np.minimum(size,np.ceil(poly.max(axis=(0,1))).astype(int)+padding)
        sl=np.s_[y0:y1,x0:x1];inside=owner[sl]==i
        if not inside.any():
            r=rows[:1];x,y=np.clip(np.floor(uv[r].mean(axis=1)).astype(int)[0],0,size-1)
            shade(np.array([y]),np.array([x]),r,np.array([1/3]),np.array([1/3]));inside=owner[sl]==i;tiny+=1
        missing=~inside
        if missing.any():
            sy,sx=distance_transform_edt(missing,return_distances=False,return_indices=True)
            for image in ((albedo,mr,height,mask) if atlas["kind"]=="surface-atlas/2" and route is not None else (albedo,mr,height)):
                tile=image[sl];tile[missing]=tile[sy[missing],sx[missing]]
    require(route is None or (areaCounts[0]>0 if panel else np.all(areaCounts>0)),f"Atlas undersamples the decoration: ink texels {areaCounts.tolist()}. Increase resolution, change placement or use a wider visible motif.")
    # Derivatives of a physical relief height in the two UV tangent directions.
    dy,dx=np.gradient(height);factor=atlas["pixelsPerSourceUnit"]/scale
    detail=atlas.get("detailIslands",[])
    if detail:
        factors=np.full(atlas["islands"]+1,factor,dtype=np.float32)
        factors[detail]*=atlas["detailDensityMultiplier"]
        factor=factors[owner]
    normal=np.empty_like(albedo);den=np.sqrt(1+(dx*factor)**2+(dy*factor)**2)
    normal[:,:,0]=np.rint(127.5*(1-dx*factor/den));normal[:,:,1]=np.rint(127.5*(1+dy*factor/den));normal[:,:,2]=np.rint(127.5*(1+1/den))
    result={"kind":"prop-paint/1" if not industrial and not panel and route is not None and atlas["kind"]=="surface-atlas/1" else "prop-paint/2",
            "chartDigest":chart_digest(atlas),"size":size,"openSeam":True,"baseColor":base_color,
            "roughness":base_rough,"metallic":float(bool(industrial and base["family"]=="metal")),"style":style,"subpixelIslands":tiny,
            "albedo":png(Image.fromarray(albedo)),"metalRough":png(Image.fromarray(mr)),"normal":png(Image.fromarray(normal))}
    if result["kind"]=="prop-paint/2":result["application"]="base" if route is None else "decorated"
    if panel:
        result.update(decal="screen-print",printSizeMm=[route["widthMm"],route["heightMm"]],
                      surfaceInkTexels=int(areaCounts[0]),inkPixels=int((mask>0).sum()),mask=png(Image.fromarray(mask)),artwork=art)
    elif route is not None:
        result.update(zoneInkTexels=areaCounts.tolist(),inkWidthMm=float(span[1]-span[0]),inkPixels=int((mask>0).sum()),
                      mask=png(Image.fromarray(mask)),artwork=art)
    return result
