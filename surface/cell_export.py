import numpy as np

from .cells import IDENTITY, bases, indexed_cells
from .model import triangle_mesh


def bake_cells(mesh,name,only):
    atlas=mesh.records[name]["value"];faces=np.asarray(atlas["faces"]);uv=atlas["cornerUV"]
    xyz,tri,edges=indexed_cells(mesh,faces,atlas["refinedRows"],atlas["cornerBarycentric"])
    weights=np.broadcast_to(bases(atlas),(len(faces),3,3))
    parents=list(faces);pieces=[];extra_tri=[];extra_xyz=[]
    if not only:
        uncovered=np.ones(len(mesh.triangles),bool);uncovered[faces]=False
        # Match arbitrary cut fractions along the boundary of a partial chart.
        for f in np.flatnonzero(uncovered):
            source=mesh.triangles[f];sides=mesh.edge_ids[f]
            if not any(int(e) in edges for e in sides):
                parents.append(f);pieces.append(IDENTITY);extra_tri.append(source);continue
            boundary=[]
            for side,edge in enumerate(sides):
                j=(side+1)%3;boundary.append((source[side],IDENTITY[side]))
                reverse=source[side]>source[j]
                for t,index in sorted(edges.get(int(edge),()),reverse=bool(reverse)):
                    u=1-t if reverse else t;boundary.append((index,(1-u)*IDENTITY[side]+u*IDENTITY[j]))
            c=len(xyz)+len(extra_xyz);extra_xyz.append(mesh.xyz[source].mean(0))
            for (ia,wa),(ib,wb) in zip(boundary,boundary[1:]+boundary[:1]):
                extra_tri.append([ia,ib,c]);pieces.append([wa,wb,[1/3]*3]);parents.append(f)
    if extra_xyz:xyz=np.vstack((xyz,extra_xyz))
    if extra_tri:tri=np.vstack((tri,extra_tri));weights=np.concatenate((weights,np.asarray(pieces)))
    if only:
        ids,inv=np.unique(tri,return_inverse=True);xyz=xyz[ids];tri=inv.reshape(-1,3)
    parents=np.asarray(parents,int);d=mesh.data
    src_corner=d["triangle_corners"][parents]
    def attribute(values,ix):
        indices=ix[src_corner];good=np.all((indices[:,None]>=0)|(weights<=1e-12),axis=2)
        out=np.full(tri.shape,-1,dtype=int)
        if not len(values):return values,out
        interp=weights@values[np.maximum(indices,0)]
        if values.shape[1]==3:
            interp/=np.maximum(np.linalg.norm(interp,axis=2,keepdims=True),1e-30)
        data,inverse=np.unique(interp[good],axis=0,return_inverse=True)
        out[good]=inverse.reshape(-1)
        return data,out
    normals,ni=attribute(d["normals"],d["corner_normal"])
    if len(extra_tri):
        tex,ti=attribute(d["texcoords"],d["corner_uv"])
    else:
        tex=np.empty((0,2));ti=np.empty(tri.shape,int)
    unique,inv=np.unique(uv.reshape(-1,2),axis=0,return_inverse=True)
    ti[:len(faces)]=len(tex)+inv.reshape(-1,3);tex=np.vstack((tex,unique))
    groups=list(mesh.meta["groups"])+[name];g=d["polygon_groups"][mesh.face_polygons[parents]].copy()
    g[:len(faces)]=len(groups)-1
    wire=() if only else mesh.loose_primitives[0]
    out=triangle_mesh(xyz,tri,unit=mesh.meta["unit"],groups=groups,group_ids=g,texcoords=tex,
                      corner_uv=ti.ravel(),normals=normals,corner_normal=ni.ravel(),wires=wire,
                      extra={k:mesh.meta[k] for k in ("frame","source_axes") if k in mesh.meta})
    out.export_parents=parents
    return out
