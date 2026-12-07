"""Rigid-motion invariant charts with an arc-length chart and a physical texel budget for authored marks."""
import numpy as np
from scipy.spatial import ConvexHull

from .cells import indexed_cells, partition
from .model import require, triangle_mesh
from .prop_geometry import millimetres
from .prop_uv import overlapped, pack, signed_double_area
from .sections import direction
from .topology import Patch, labels


def sampling_request(support,target_size,feature_mm,min_texels):
    require(support.get("kind") in ("edge-course/1","surface-region/1","panel-print/1") and type(target_size) is int and target_size>=32
            and np.isfinite(feature_mm) and feature_mm>0 and 0<min_texels<=32,"Invalid physical sampling request")
    key={"edge-course/1":"course","surface-region/1":"region","panel-print/1":"panel"}[support["kind"]]
    return {"kind":"sampling-request/1",key:support,"targetSize":target_size,
            "featureMm":float(feature_mm),"minTexels":float(min_texels)}


def reference_line(mesh,course,margin):
    def point(segment,end):return np.asarray(segment[end])@mesh.xyz[mesh.triangles[segment["face"]]]
    seg=course["segments"];path=np.array([point(s,"a") for s in seg]+[point(seg[-1],"b")])
    path[0]-=direction(path[1]-path[0])*margin*2
    path[-1]+=direction(path[-1]-path[-2])*margin*2
    return path


def arc_coordinates(points,line,right):
    """Transverse coordinate and intrinsic meridional arc length on the measured strip."""
    lateral=(points-line[0])@right;flat=points-lateral[:,None]*right
    distances=np.full(len(flat),np.inf);stations=np.zeros(len(flat));start=0.
    for p,q in zip(line,line[1:]):
        edge=q-p;length=np.linalg.norm(edge)
        if length<1e-12:continue
        t=np.clip(((flat-p)@edge)/(length*length),0,1)
        error=np.linalg.norm(flat-p-t[:,None]*edge,axis=1);better=error<distances
        stations[better]=start+t[better]*length;distances[better]=error[better];start+=length
    return np.stack((stations,lateral),axis=1),distances


def normal_sectors(normals,areas,components):
    """Cover the Gauss map of each component with bounded angle caps using dot products only."""
    assigned=np.zeros(len(normals),np.int32)
    order=np.argsort(components,kind="stable");offset=0
    for ids in np.split(order,np.cumsum(np.bincount(components))[:-1]):
        n=normals[ids];a=areas[ids]
        seed=int(np.argmax(np.round(a/a.max(),11)));nearest=np.full(len(n),-2.)
        local=np.zeros(len(n),np.int32);i=0
        while True:
            dot=np.round(n@n[seed],10);improved=dot>nearest
            nearest[improved]=dot[improved];local[improved]=i;i+=1
            seed=int(np.argmin(nearest))
            if nearest[seed]>=.73:break
        assigned[ids]=offset+local;offset+=i
    return assigned


def orient_rectangle(uv):
    """Choose the least-area enclosing rectangle in the chart's measured tangent frame."""
    origin=uv[0,0].copy();p=uv-origin
    size=np.ptp(p,axis=(0,1)).max();require(size>0,"Empty chart extent")
    # Relative rounding also fixes hull and tie decisions on symmetric rigid copies.
    local=np.round(p/size,12)
    if (signed_double_area(local)<=0).any():local=p/size
    points=np.unique(local.reshape(-1,2),axis=0)
    if len(points)>3:points=points[ConvexHull(points).vertices]
    edges=np.roll(points,-1,axis=0)-points
    angles=np.unique(np.round(np.mod(np.arctan2(edges[:,1],edges[:,0]),np.pi/2),11))
    if len(angles)>128:angles=angles[np.linspace(0,len(angles)-1,128).astype(int)]
    scores=[]
    for angle in angles:
        c,s=np.cos(angle),np.sin(angle)
        scores.append(round(float(np.ptp(points@[c,s])*np.ptp(points@[-s,c])),10))
    angle=angles[np.argmin(scores)];c,s=np.cos(angle),np.sin(angle)
    p=local@np.array([[c,-s],[s,c]])*size
    if np.ptp(p[:,:,1])>np.ptp(p[:,:,0])*(1+1e-10):p=p[:,:,[1,0]]*[1,-1]
    return p-p.min(axis=(0,1))


def tangent_chart(points,normals,areas):
    n=direction((areas[:,None]*normals).sum(0))
    seed=int(np.argmax(np.round(areas/areas.max(),11)))
    edges=np.roll(points[seed],-1,axis=0)-points[seed]
    edges-=np.outer(edges@n,n)
    lens=np.linalg.norm(edges,axis=1);along=direction(edges[np.argmax(np.round(lens/lens.max(),11))])
    return (points-points[seed,0])@np.stack((along,np.cross(n,along)),axis=1)


def pack_rectangles(sizes,size,padding):
    simple=pack(sizes,1.,size,padding)
    if simple is not None:return simple,np.zeros(len(sizes),bool)
    boxes=np.maximum(1,np.ceil(sizes)).astype(int)+2*padding
    if np.any(boxes>size) or np.prod(boxes,axis=1).sum()>size*size:return None,None
    order=np.lexsort((np.arange(len(boxes)),-boxes.min(1),-boxes.max(1)))
    free=np.empty((2*len(boxes)+1,4),int);free[0]=[0,0,size,size];count=1
    origins=np.zeros_like(boxes);rotated=np.zeros(len(boxes),bool)
    for i in order:
        choices=free[:count,2:];w,h=boxes[i]
        remaining=choices[:,None,:]-np.array([[w,h],[h,w]])[None,:,:]
        valid=remaining.min(2)>=0
        if not valid.any():return None,None
        # Prefer a tight short side, then the shorter residual long side.
        scores=remaining.min(2)*(size+1)+remaining.max(2)
        j,turn=divmod(int(np.argmin(np.where(valid,scores,np.iinfo(np.int64).max))),2)
        if turn:w,h=h,w
        x,y,fw,fh=free[j];origins[i]=[x+padding,y+padding];rotated[i]=bool(turn)
        count-=1;free[j]=free[count]
        right=fw-w;above=fh-h
        if right:
            free[count]=[x+w,y,right,fh if right>above else h];count+=1
        if above:
            free[count]=[x,y+h,w if right>above else fw,above];count+=1
    return origins,rotated


def layout(patch,resolution,gutter,request=None,boost=1.,*,pin_samples=False,metric=None):
    require(128<=resolution<=8192 and 1<=gutter<=32 and len(patch.faces)>0,"Invalid atlas layout")
    mesh=patch.mesh;course=request.get("course") if request else None
    panel=request.get("panel") if request else None
    prints=request.get("prints") if request else None
    planes=[];affected=np.zeros(len(patch.faces),bool)
    if request:
        require(request.get("kind")=="sampling-request/1" and sum(k in request for k in ("course","region","panel","prints"))==1,
                "Expected one named region or measured curve and a physical sampling request")
        require(request["targetSize"]<=resolution,"Target mip cannot exceed the full atlas resolution")
        scale=millimetres(mesh)
    if prints:
        from .print_layout import planes_for
        for frame in prints:
            planes.extend(planes_for(frame,scale))
            match=np.isin(patch.faces,frame["faces"])
            affected|=np.isin(patch.parts[1],np.unique(patch.parts[1][match]))
    elif course:
        right=np.asarray(course["axis"]);front=np.asarray(course["front"]);up=np.asarray(course["up"])
        margin=max(1.5,course["widthMm"]*.45)/scale
        line=reference_line(mesh,course,margin)
        start=np.asarray(course["segments"][0]["a"])@mesh.xyz[mesh.triangles[course["segments"][0]["face"]]]
        end=np.asarray(course["segments"][-1]["b"])@mesh.xyz[mesh.triangles[course["segments"][-1]["face"]]]
        half=course["widthMm"]/(2*scale)+margin
        planes=[(right,course["station"]-half),(right,course["station"]+half),(front,start@front-margin),(up,end@up-margin)]
        seed_faces=[s["face"] for s in course["segments"]]
        require(np.isin(seed_faces,patch.faces).all(),"Course not contained in the requested surface")
        parts=patch.parts[1];affected=np.isin(parts,parts[np.searchsorted(patch.faces,seed_faces)])
    elif panel:
        frame=np.column_stack((panel["horizontal"],panel["vertical"]))
        center=np.asarray(panel["center"]);seed_faces=panel["faces"]
        require(np.isin(seed_faces,patch.faces).all(),"Print lies outside the requested surface")
        extra=max(1.,2*request["featureMm"])
        half=(np.array([panel["widthMm"],panel["heightMm"]])/2+extra)/scale
        planes=[(ax,float(center@ax+sign*extent)) for ax,extent in zip(frame.T,half) for sign in (-1,1)]
        parts=patch.parts[1];affected=np.isin(parts,parts[np.searchsorted(patch.faces,seed_faces)])
    snap_distance=float(np.ptp(mesh.xyz,axis=0).max())*8*np.finfo("f4").eps if prints else 0.
    faces,rows,weights=partition(patch,affected,planes,snap_distance)
    xyz,tri,_=indexed_cells(mesh,faces,rows,weights)
    work=Patch(triangle_mesh(xyz,tri,unit=mesh.meta["unit"])) if len(rows) else patch
    points=xyz[tri];cross=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    areas=np.linalg.norm(cross,axis=1)
    require(np.all(areas>0),"Intrinsic UV requires positive-area triangles")
    normals=cross/areas[:,None];sectors=normal_sectors(normals,areas,work.parts[1])
    focus=np.zeros(len(faces),bool)
    if prints:
        from .print_layout import protected_cells
        assignment,print_uv=protected_cells(points,faces,prints,scale)
        focus=assignment>=0
        sectors[focus]=sectors.max()+1+assignment[focus]
    elif course:
        uv_line,errors=arc_coordinates(xyz,line,right)
        center=points.mean(1)
        focus=(np.isin(faces,patch.faces[affected])&(abs(center@right-course["station"])<=half+1e-8)&
               (center@front>=planes[2][1]-1e-8)&(center@up>=planes[3][1]-1e-8)&
               (errors[tri].max(axis=1)*scale<max(.25,course["edgeProfileMismatchMm"]+.18)))
        sign=signed_double_area(uv_line[tri])
        focus&=abs(sign)>areas*1e-5
        sectors[focus]=sectors.max()+1+(sign[focus]<0).astype(np.int32)
        require(focus.any(),"The measured feature has no valid intrinsic support")
    elif panel:
        uv_line=(xyz-center)@frame
        focus=np.isin(faces,seed_faces)&np.all(abs(uv_line[tri].mean(1))<=half+1e-8,axis=1)
        require(focus.any(),"No cells carry the panel print")
        sectors[focus]=sectors.max()+1
    elif request:
        region=request["region"]["faces"]
        require(len(region) and np.isin(region,faces).all(),"Priority region is outside the surface")
        focus=np.isin(faces,region);sectors=sectors*2+focus
    if metric is not None:
        policy, levels, unit_mm = metric
        require(request is None and pin_samples, "Tiered layouts require independent metric charts")
        sectors = sectors * 3 + levels[faces] - 1
    _,pa,pb=work.pairs;a,b=pa//3,pb//3;same=sectors[a]==sectors[b]
    _,group=labels(len(faces),a[same],b[same])
    if prints:
        # A source UV slit may already duplicate vertices. The analytical chart
        # shares coordinates there without changing the source topology.
        group=group.astype(np.int64)
        group[focus]=group.max()+1+assignment[focus]
        _,group=np.unique(group,return_inverse=True)
    # Disconnected folds in the same physical window cannot borrow the artwork budget.
    if course:
        carrier=np.isin(faces,seed_faces)&focus
        focus&=np.isin(group,np.unique(group[carrier]))
        require(focus.any(),"Measured path did not reach a detail chart")
    order=np.argsort(group,kind="stable");uv=np.empty((len(faces),3,2))
    islands=[];detail=[];fallbacks=0
    for ids in np.split(order,np.cumsum(np.bincount(group))[:-1]):
        active=bool(focus[ids[0]])
        if active and prints:
            local=np.round(print_uv[ids],11)
            if signed_double_area(local[:1])[0]<0:local[:,:,1]*=-1
            require(np.all(signed_double_area(local)>0) and not overlapped(local),
                    "Protected print folds or overlaps itself. Narrow the face selection or adjust its frame.")
        elif active and (course or panel):
            local=uv_line[tri[ids]].copy()
            if signed_double_area(local[:1])[0]<0:local[:,:,1]*=-1
        else:local=tangent_chart(points[ids],normals[ids],areas[ids])
        if not (active and prints) and (np.any(signed_double_area(local)<=0) or overlapped(local)):
            fallbacks+=1
            for j in ids:
                one=np.array([j]);p=tangent_chart(points[one],normals[one],areas[one])
                uv[one]=orient_rectangle(p)
                if active:detail.append(len(islands))
                islands.append(one)
        else:
            uv[ids]=orient_rectangle(local)
            if active:detail.append(len(islands))
            islands.append(ids)
    sizes=np.array([uv[ids].max(axis=(0,1)) for ids in islands])
    # Snap only packing extents for stable integer ceilings near exact symmetries.
    sizes=np.round(sizes,9);is_detail=np.zeros(len(sizes),bool);is_detail[detail]=True
    if pin_samples:
        # The incenter is inside its triangle. If its disk contains no guaranteed
        # texel center for arbitrary phase, reserve slack to place it on one.
        opposite=np.linalg.norm(np.roll(uv,-1,axis=1)-np.roll(uv,-2,axis=1),axis=2)
        perimeter=opposite.sum(1);radius=signed_double_area(uv)/perimeter
        witnesses=np.array([ids[np.argmax(np.round(radius[ids]/radius[ids].max(),11))] for ids in islands])
        bary=opposite[witnesses]/perimeter[witnesses,None]
        radii=radius[witnesses]
    minimum=0.
    if request:
        # Convert the local chart's least singular value to a conservative texel budget.
        ids=np.flatnonzero(focus);world=points[ids,1:]-points[ids,:1]
        flat=uv[ids,1:]-uv[ids,:1];gram=world@np.swapaxes(world,1,2)
        jac=np.linalg.solve(np.linalg.cholesky(gram),flat)
        least=float(np.linalg.svd(jac,compute_uv=False)[:,-1].min())
        minimum=scale*request["minTexels"]*resolution/(request["targetSize"]*request["featureMm"]*least)
    def place(base,feature):
        rates=np.where(is_detail,max(feature,base*boost),base)
        reserve=(radii*rates<.72)[:,None]*2 if pin_samples else 0.
        origins,turn=pack_rectangles(sizes*rates[:,None]+reserve,resolution,gutter)
        return origins,rates,turn
    requested=minimum
    if metric is not None:
        from .precision import physical_packing
        resolution, origins, rates, turn = physical_packing(
            points, uv, islands, radii, sizes, levels[faces], policy, unit_mm)
        low = float(rates.min())
    else:
        require(place(0,0)[0] is not None,"Too many islands for the chosen resolution and gutter")
        if place(0,minimum)[0] is None:
            lo,hi=0.,minimum
            for _ in range(26):
                mid=(lo+hi)/2
                if place(0,mid)[0] is None:hi=mid
                else:lo=mid
            minimum=lo*.97
        low=0.;high=resolution/sizes.max()
        for _ in range(26):
            mid=(low+high)/2
            if place(mid,minimum)[0] is None:high=mid
            else:low=mid
        require(low>0,"Insufficient space for base charts")
        origins,rates,turn=place(low,minimum)
    membership=np.empty(len(faces),"<u4")
    for i,ids in enumerate(islands):
        if turn[i]:
            p=uv[ids][:,:,[1,0]]*[1,-1];uv[ids]=p-p.min(axis=(0,1))
        offset=origins[i].astype(float)
        if pin_samples and radii[i]*rates[i]<.72:
            witness=bary[i]@uv[witnesses[i]]*rates[i]+offset
            offset+=1.5+np.floor(np.round(witness,10))-witness
        uv[ids]=(uv[ids]*rates[i]+offset)/resolution;membership[ids]=i
    signed=signed_double_area(uv)
    require(np.all(signed>0) and np.all((uv>=0)&(uv<=1)),"Invalid intrinsic packing")
    if prints:
        exported_uv=uv.copy();exported_uv[:,:,1]=1-exported_uv[:,:,1]
        require(np.all(signed_double_area(exported_uv.astype("<f4").astype(float))<0),
                "A print triangle collapses in game UV precision. Adjust the print boundary, size or atlas resolution.")
    result={"kind":"surface-atlas/2","method":"local-normal-caps-and-arc-length","faces":faces.astype("<u4"),
            "refinedRows":rows,"cornerBarycentric":weights,"cornerUV":uv,"island":membership,"resolution":resolution,
            "gutterPx":gutter,"islands":len(islands),"sourceFaces":len(patch.faces),"occupancy":float(signed.sum()/2),
            "pixelsPerSourceUnit":low,"detailIslands":detail,"detailDensityMultiplier":float(rates[detail[0]]/low) if detail else 1.,
            "overlapFallbacks":fallbacks,"maxAreaStretch":float(np.max(areas/(signed*(resolution/rates[membership])**2)))}
    if pin_samples:
        tex=uv[witnesses].copy();tex[:,:,1]=1-tex[:,:,1]
        tex=tex.astype("<f4").astype(float)*resolution
        c=(bary[:,None,:]@tex)[:,0];d=np.floor(c)+.5-tex[:,0]
        weights=np.linalg.solve((tex[:,1:]-tex[:,:1]).transpose(0,2,1),d[:,:,None])[:,:,0]
        require(np.all(weights>=-1e-8) and np.all(weights.sum(1)<=1+1e-8),
                "A native island cannot retain its texel witness at export precision; increase the resolution")
        result.update(texelWitnesses=len(islands),phaseAlignedIslands=int(np.sum(radii*rates<.72)))
    if request:
        attained=float(request["minTexels"]*rates[detail[0]]/requested)
        result["sampling"]={**{k:request[k] for k in ("targetSize","featureMm","minTexels")},"attainedTexels":attained,
                            "budgetMet":attained+1e-7>=request["minTexels"],"detailCells":int(focus.sum()),
                            "support":"print" if prints else "course" if course else "panel" if panel else "region",
                            "detailPixelsPerMm":float(rates[detail[0]]/scale)}
    return result
