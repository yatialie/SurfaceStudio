"""Whole-object UVs with original face addresses, metric density and explicit island gutters."""
import numpy as np
import shapely
from shapely import STRtree

from .model import require
from .prop_geometry import geometry
from .topology import labels


def signed_double_area(uv):
    a=uv[:,1]-uv[:,0]; b=uv[:,2]-uv[:,0]
    return a[:,0]*b[:,1]-a[:,1]*b[:,0]


def overlapped(uv):
    """Interior-to-interior area intersection. Sharing an edge or vertex is valid."""
    if len(uv)<2:return False
    polygons=shapely.polygons(uv)
    tree=STRtree(polygons)
    for start in range(0,len(uv),256):
        a,b=tree.query(polygons[start:start+256])
        a+=start; keep=a<b
        if np.any(shapely.relate_pattern(polygons[a[keep]],polygons[b[keep]],"2********")):
            return True
    return False


def island_rects(uv,groups):
    result=[]
    for faces in groups:
        p=uv[faces].copy()
        size=np.ptp(p,axis=(0,1))
        if size[1]>size[0]:
            p=p[:,:,[1,0]];p[:,:,1]*=-1
            size=size[::-1]
        uv[faces]=p-p.min(axis=(0,1))
        result.append(size)
    return np.asarray(result)


def pack(sizes,scale,size,gutter):
    boxes=np.maximum(1,np.ceil(sizes*scale)).astype(int)+2*gutter
    order=np.lexsort((np.arange(len(boxes)),-boxes[:,0],-boxes[:,1]))
    placements=np.empty_like(boxes)
    shelves=[]; bottom=0
    for i in order:
        w,h=boxes[i]
        if w>size:return None
        # First fit by decreasing height. Each row reserves its tallest rectangle.
        for row in shelves:
            if row[0]+w<=size:break
        else:
            if bottom+h>size:return None
            row=[0,bottom];shelves.append(row);bottom+=h
        placements[i]=row[0]+gutter,row[1]+gutter
        row[0]+=w
    return placements


def legacy_atlas(patch,resolution=2048,gutter=4,course=None,boost=1.):
    require(128<=resolution<=8192 and 1<=gutter<=32,"Invalid atlas resolution or pixel gutter")
    mesh=patch.mesh;g=geometry(mesh);faces=patch.faces
    require(len(faces)>0 and np.all(g["area"][faces]>0),"UV unwrap requires nondegenerate triangles")
    normals=g["normals"][faces];drop=np.argmax(abs(normals),axis=1)
    sign=normals[np.arange(len(faces)),drop]>0
    direction=drop*2+sign
    uv=np.empty((len(faces),3,2));xyz=g["corners"][faces]
    for axis in range(3):
        keep=drop==axis
        uv[keep]=xyz[keep][:,:,[ (axis+1)%3, (axis+2)%3 ]]
    uv[~sign,:,1]*=-1
    _,ha,hb=patch.pairs
    a,b=ha//3,hb//3;same=direction[a]==direction[b]
    count,group=labels(len(faces),a[same],b[same])
    order=np.argsort(group,kind="stable")
    groups=[];splits=0
    for part in np.split(order,np.cumsum(np.bincount(group))[:-1]):
        if overlapped(uv[part]):
            groups.extend(np.split(part,len(part)));splits+=1
        else:groups.append(part)
    sizes=island_rects(uv,groups)
    factors=np.ones(len(groups));high_detail=[]
    if course is not None:
        require(course.get("kind")=="edge-course/1" and 1<=boost<=12,"Detail unwrap expects a course and density multiplier from 1 to 12")
        ink_faces={s["face"] for path in [course["segments"],*course["sideWitnesses"]] for s in path}
        marked=np.isin(faces,list(ink_faces));require(marked.any(),"Detail course lies outside this UV selection")
        high_detail=[i for i,part in enumerate(groups) if marked[part].any()]
        factors[high_detail]=boost
        sizes=sizes*factors[:,None]
    upper=resolution/max(sizes.max(),1e-100);low=0.
    require(pack(sizes,0,resolution,gutter) is not None,"Increase atlas resolution or reduce gutter for this many islands")
    for _ in range(22):
        mid=(upper+low)/2
        if pack(sizes,mid,resolution,gutter) is None:upper=mid
        else:low=mid
    require(low>0,"Could not fit nonempty UV islands")
    origins=pack(sizes,low,resolution,gutter)
    islands=np.empty(len(faces),"<u4")
    for i,part in enumerate(groups):
        uv[part]=(uv[part]*(low*factors[i])+origins[i])/resolution;islands[part]=i
    area=signed_double_area(uv)/2
    require(np.all(area>0) and np.all((0<=uv)&(uv<=1)),"Invalid packed UV")
    return {"kind":"surface-atlas/1","faces":faces.astype("<u4"),"cornerUV":uv,"island":islands,
            "resolution":resolution,"gutterPx":gutter,"islands":len(groups),"overlapFallbacks":splits,
            "occupancy":float(area.sum()),"pixelsPerSourceUnit":float(low),
            "detailIslands":high_detail,"detailDensityMultiplier":boost,
            "maxAreaStretch":float(np.max(g["area"][faces]/(area*(resolution/(low*factors[islands]))**2)))}


def auto_atlas(patch,resolution=2048,gutter=4,course=None,boost=1.,*,target_size=None,feature_mm=None,min_texels=3.,priority_region=None):
    from .intrinsic_uv import layout,sampling_request
    require(1<=boost<=12,"Invalid detail density multiplier")
    request=None
    require(course is None or priority_region is None,"Choose one course or region per sampling request")
    if course is not None or priority_region is not None:
        default_mm=1. if course is None or course.get("kind")=="panel-print/1" else course["widthMm"]/8
        request=sampling_request(course if course is not None else priority_region,target_size if target_size is not None else min(1024,resolution),
                                 feature_mm if feature_mm is not None else default_mm,min_texels)
    else:
        require(target_size is None and feature_mm is None,"A physical detail request requires a course")
    return layout(patch,resolution,gutter,request,boost,pin_samples=True)
