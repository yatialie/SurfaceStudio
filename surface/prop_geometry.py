"""Anonymous assembly measurements. Component and facet IDs refer to original faces."""
import numpy as np

from .model import require
from .sections import direction
from .topology import Patch, labels


def geometry(mesh):
    if hasattr(mesh, "_prop_geometry"):
        return mesh._prop_geometry
    domain=Patch(mesh)
    xyz=mesh.xyz[mesh.triangles]
    cross=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    twice_area=np.linalg.norm(cross,axis=1)
    normals=cross/np.maximum(twice_area[:,None],1e-100)
    _,first,second=domain.pairs
    a,b=first//3,second//3
    smooth=(normals[a]*normals[b]).sum(axis=1)>np.cos(np.deg2rad(2.5))
    _,facets=labels(len(xyz),a[smooth],b[smooth])
    result={"component":domain.parts[1],"facet":facets,"normals":normals,"area":twice_area/2,
            "corners":xyz,"pairs":(a,b)}
    for key in ("component","facet"):
        ids=result[key]
        result[key+"Order"]=np.argsort(ids,kind="stable")
        result[key+"Offsets"]=np.r_[0,np.cumsum(np.bincount(ids))]
    mesh._prop_geometry=result
    return result


def index_record(patch):
    require(patch.whole,"The assembly index uses the whole mesh")
    g=geometry(patch.mesh)
    return {"kind":"surface-index/1","component":g["component"],"facet":g["facet"],
            "facetAngleDegrees":2.5,"adjacency":"original manifold edges"}


def ids_for(mesh,kind,ids):
    g=geometry(mesh)
    require(kind in ("component","facet"),"Choose component or facet")
    off=g[kind+"Offsets"]; order=g[kind+"Order"]
    require(len(ids)>0 and all(type(i) is int and 0<=i<len(off)-1 for i in ids),"Invalid geometry IDs")
    return np.unique(np.concatenate([order[off[i]:off[i+1]] for i in set(ids)]))


def region(patch,kind,ids):
    faces=ids_for(patch.mesh,kind,ids)
    if not patch.whole:
        faces=np.intersect1d(faces,patch.faces)
    require(len(faces),"Empty region")
    return {"kind":"surface-region/1","faces":faces.astype("<u4"),"basis":kind,"ids":sorted(set(ids))}


def facts(patch,kind="component",offset=0,limit=48):
    require(kind in ("component","facet") and offset>=0 and 1<=limit<=160,"Invalid page or geometry kind")
    g=geometry(patch.mesh); membership=g[kind][patch.faces]
    totals=np.bincount(membership,weights=g["area"][patch.faces])
    ranked=np.flatnonzero(totals>0)
    ranked=ranked[np.argsort(-totals[ranked],kind="stable")]
    result=[]
    for i in ranked[offset:offset+limit]:
        f=ids_for(patch.mesh,kind,[int(i)])
        if not patch.whole:f=np.intersect1d(f,patch.faces)
        pts=g["corners"][f]; weights=g["area"][f]
        lo=pts.min(axis=(0,1));hi=pts.max(axis=(0,1))
        center=np.average(pts.mean(axis=1),axis=0,weights=weights)
        normal=g["normals"][f[np.argmax(weights)]]
        result.append({"id":int(i),"faces":len(f),"area":round(float(weights.sum()),4),
                       "center":center.round(4).tolist(),"min":lo.round(4).tolist(),"max":hi.round(4).tolist(),
                       "dominantFaceNormal":normal.round(4).tolist(),
                       "component":int(g["component"][f[0]])})
    return {"kind":kind,"total":len(ranked),"unit":patch.mesh.meta["unit"],"items":result}


def relationship(patch,ra,rb):
    from scipy.spatial import cKDTree
    from .agent_geometry import nearest_surface
    mesh=patch.mesh;g=geometry(mesh)
    a=np.asarray(ra["faces"]);b=np.asarray(rb["faces"])
    x,y=g["pairs"]
    ma=np.zeros(len(mesh.triangles),bool);mb=ma.copy();ma[a]=True;mb[b]=True
    adjacency=(ma[x]&mb[y])|(mb[x]&ma[y])
    p=g["corners"][a].reshape(-1,3);q=g["corners"][b].reshape(-1,3)
    gaps=np.maximum(0,np.maximum(q.min(0)-p.max(0),p.min(0)-q.max(0)))
    lower=float(np.linalg.norm(gaps));best=np.inf;witness=None
    for first,second,reverse in ((a,b,False),(b,a,True)):
        source=Patch(mesh,first);other=Patch(mesh,second)
        vertex_ids=source.vertices;points=mesh.xyz[vertex_ids]
        d,_=cKDTree(mesh.xyz[other.vertices]).query(points,k=1)
        probes=np.unique(np.r_[np.argsort(d,kind="stable")[:4],points.argmin(0),points.argmax(0)])
        for i in probes:
            hit=nearest_surface(other,points[i])
            dist=float(np.linalg.norm(np.asarray(hit["xyz"])-points[i]))
            if dist<best:
                best=dist;pair=[{"vertex":int(vertex_ids[i]),"xyz":points[i].tolist()},hit]
                witness=pair[::-1] if reverse else pair
            if best<=lower+1e-10:break
        if best<=lower+1e-10:break
    return {"sharedFaceCount":int((ma&mb).sum()),"sharedManifoldEdges":int(adjacency.sum()),
            "boundingBoxGapLowerBound":lower,"surfaceGapInterval":[lower,max(lower,best)],"surfaceWitness":witness,
            "centerOffset":((q.min(0)+q.max(0)-p.min(0)-p.max(0))/2).tolist()}


def facing_region(patch,parent,axis,depth_mm,max_angle):
    """Select the outer, front-facing skin of a measured part in its own signed frame."""
    require(0<max_angle<90 and depth_mm>0,"Invalid front skin angle or depth")
    ids=np.asarray(parent["faces"]);g=geometry(patch.mesh);axis=direction(axis)
    extent=g["corners"][ids]@axis
    at_front=extent.mean(1)>=extent.max()-depth_mm/millimetres(patch.mesh)
    parallel=g["normals"][ids]@axis>=np.cos(np.deg2rad(max_angle))
    selected=ids[at_front&parallel]
    if not patch.whole:selected=np.intersect1d(selected,patch.faces)
    require(len(selected),"No outward-facing surface in that physical depth")
    return {"kind":"surface-region/1","faces":selected.astype("<u4"),"basis":"facing",
            "direction":axis.tolist(),"depthMm":depth_mm,"angleDegrees":max_angle}


def frame(up,front):
    up=direction(up);front=direction(front)
    require(abs(float(up@front))<.1,"Up and front must be nearly perpendicular")
    front=direction(front-up*(up@front))
    return direction(np.cross(up,front)),up,front


def millimetres(mesh):
    scale={"mm":1.,"cm":10.,"m":1000.}.get(mesh.meta["unit"])
    require(scale is not None,"Physical design requires source units. Import with --unit mm, cm or m.")
    return scale
