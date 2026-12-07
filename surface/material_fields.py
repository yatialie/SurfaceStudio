"""Millimetre-scale geometric fields used by the material baker."""
import numpy as np

from .model import require
from .prop_geometry import frame,geometry,millimetres
from .topology import Patch


class GeometryFields:
    def __init__(self,mesh,up,front):
        self.mesh=mesh;self.scale=millimetres(mesh)
        self.axes=np.column_stack(frame(up,front))
        v=(mesh.xyz-mesh.xyz[0])@self.axes*self.scale
        self.reference_mm=mesh.xyz[0]*self.scale
        self.center=(v.min(0)+v.max(0))*.5
        self.xyz=v-self.center
        self.tri=self.xyz[mesh.triangles]
        self.normals=geometry(mesh)["normals"]@self.axes
        self.lo=self.tri.min(1);self.hi=self.tri.max(1)
        self.component=geometry(mesh)["component"]
        self.edge_set={};self.candidates={}
        root=Patch(mesh);edge,ha,hb=root.pairs
        a,b=ha//3,hb//3
        dot=(self.normals[a]*self.normals[b]).sum(1)
        bend=dot<np.cos(np.deg2rad(18))
        # At a convex joint each opposite vertex is behind the other face's outward plane.
        depth=np.einsum("ij,ij->i",self.tri[b,(hb%3+2)%3]-self.tri[a,ha%3],self.normals[a])
        for mode,ok in (("convex",bend&(depth<-.00001)),("recess",bend&(depth>.00001))):
            ids=edge[ok];self.edge_set[mode]=(self.xyz[mesh.data["edges"][ids]],self.component[a[ok]])

    def edge_distance(self,mode,faces,points,radius):
        segments,parts=self.edge_set[mode];distance=np.full(len(points),radius)
        if not len(segments):return distance
        key=(mode,float(radius));lookup=self.candidates.get(key)
        if lookup is None:
            lookup={};self.candidates[key]=lookup
        lo=segments.min(1);hi=segments.max(1)
        for face in np.unique(faces):
            f=int(face)
            if f not in lookup:
                lookup[f]=np.flatnonzero((parts==self.component[f])&(hi>=self.lo[f]-radius).all(1)&(lo<=self.hi[f]+radius).all(1))
            candidates=lookup[f]
            if not len(candidates):continue
            select=faces==face;p=points[select];best=np.full(len(p),radius**2)
            for a,b in segments[candidates]:
                delta=b-a;t=np.clip(((p-a)@delta)/max(delta@delta,1e-18),0,1)
                d=p-a-t[:,None]*delta;best=np.minimum(best,np.einsum("ij,ij->i",d,d))
            distance[select]=np.sqrt(best)
        return distance


class RayTree:
    """Median BVH, packet traversal for the fixed directions of the AO integral."""
    def __init__(self,tri):
        self.tri=tri;centers=tri.mean(1);self.nodes=[]
        def build(ids):
            index=len(self.nodes);self.nodes.append(None)
            box=(tri[ids].min((0,1)),tri[ids].max((0,1)))
            if len(ids)<=12:self.nodes[index]=(*box,None,None,ids)
            else:
                axis=np.argmax(np.ptp(centers[ids],axis=0));mid=len(ids)//2
                order=ids[np.argpartition(centers[ids,axis],mid)]
                left=build(order[:mid]);right=build(order[mid:]);self.nodes[index]=(*box,left,right,None)
            return index
        build(np.arange(len(tri)))

    def occluded(self,p,owners,d,radius):
        blocked=np.zeros(len(p),bool);stack=[(0,np.arange(len(p)))]
        # A tiny nonzero denominator represents a parallel slab; exact parallel axes are checked separately.
        parallel=abs(d)<1e-12;inv=np.divide(1.,d,out=np.zeros(3),where=~parallel)
        while stack:
            node,ids=stack.pop();ids=ids[~blocked[ids]]
            if not len(ids):continue
            lo,hi,left,right,leaves=self.nodes[node];orig=p[ids]
            t1=(lo-orig)*inv;t2=(hi-orig)*inv
            near=np.minimum(t1,t2);far=np.maximum(t1,t2)
            near[:,parallel]=-np.inf;far[:,parallel]=np.inf
            hit=np.maximum(near.max(1),0)<=np.minimum(far.min(1),radius)
            if parallel.any():hit&=np.all((orig[:,parallel]>=lo[parallel])&(orig[:,parallel]<=hi[parallel]),axis=1)
            ids=ids[hit]
            if not len(ids):continue
            if leaves is None:stack.extend(((right,ids),(left,ids)));continue
            tri=self.tri[leaves];ab=tri[:,1]-tri[:,0];ac=tri[:,2]-tri[:,0];h=np.cross(d,ac)
            det=(ab*h).sum(1);valid=abs(det)>1e-12
            if not valid.any():continue
            face=leaves[valid];ab,ac,h,det=ab[valid],ac[valid],h[valid],det[valid]
            rel=p[ids,None]-self.tri[face,0]
            u=np.einsum("rfi,fi->rf",rel,h)/det
            q=np.cross(rel,ab);v=q@d/det;t=np.einsum("rfi,fi->rf",q,ac)/det
            blocked[ids]|=np.any((u>=0)&(v>=0)&(u+v<=1)&(t>.001)&(t<radius)&(owners[ids,None]!=face),axis=1)
        return blocked


class AmbientField:
    def __init__(self,geo,radius,spacing,directions):
        require(0<radius<=10000 and spacing>0 and 8<=directions<=128,"Invalid AO distance, spacing or directions")
        self.radius=radius;self.spacing=spacing;self.directions=directions
        tri=geo.tri;longest=np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2).max(1)
        # A regular barycentric lattice supports smooth AO over large, sparsely triangulated boards.
        self.order=np.clip(np.ceil(longest/spacing).astype(int),1,32)
        counts=(self.order+1)*(self.order+2)//2;self.offset=np.r_[0,np.cumsum(counts)[:-1]]
        count=int(counts.sum());self.values=np.empty(count,np.float32)
        tree=RayTree(tri);normals=geo.mesh.data["normals"];corners=geo.mesh.data["triangle_corners"]
        normal_ix=geo.mesh.data["corner_normal"][corners]
        directions3=[]
        for k in range(directions):
            y=1-2*(k+.5)/directions;r=np.sqrt(1-y*y);phi=k*np.pi*(3-np.sqrt(5))
            directions3.append(np.array([r*np.cos(phi),y,r*np.sin(phi)]))
        for order in np.unique(self.order):
            u,v=np.triu_indices(order+1);v=v-u
            w=np.column_stack((1-(u+v)/order,u/order,v/order))
            group=np.flatnonzero(self.order==order)
            stride=max(1,36000//len(w))
            for start in range(0,len(group),stride):
                f=group[start:start+stride];owners=np.repeat(f,len(w))
                pts=((w*.99997+.00001)@tri[f]).reshape(-1,3)
                n=np.broadcast_to(geo.normals[f,None],(len(f),len(w),3)).copy()
                good=np.all(normal_ix[f]>=0,axis=1)
                if good.any() and len(normals):
                    sn=(w@normals[normal_ix[f[good]]])@geo.axes
                    sn/=np.maximum(np.linalg.norm(sn,axis=2,keepdims=True),1e-12)
                    n[good]=np.where(((sn*n[good]).sum(2)>.2)[:,:,None],sn,n[good])
                n=n.reshape(-1,3);pts+=geo.normals[owners]*max(.003,min(.03,spacing*.00075))
                total=np.zeros(len(n));occ=np.zeros(len(n))
                for d in directions3:
                    weight=n@d;ids=np.flatnonzero(weight>0)
                    if not len(ids):continue
                    total[ids]+=weight[ids]
                    block=tree.occluded(pts[ids],owners[ids],d,radius)
                    occ[ids[block]]+=weight[ids[block]]
                index=self.offset[f,None]+np.arange(len(w))
                self.values[index.ravel()]=np.clip(1-occ/np.maximum(total,1e-12),0,1)
        self.report={"method":"finite-radius cosine-weighted triangle rays","radiusMm":radius,"spacingMm":spacing,
                     "directions":directions,"probes":count,"maxSubdivision":int(self.order.max()),
                     "min":float(self.values.min()),"meanProbeValue":float(self.values.mean())}

    def sample(self,face,w):
        n=self.order[face];x=np.clip(w[:,1],0,1)*n;y=np.minimum(np.clip(w[:,2],0,1)*n,n-x)
        i=np.minimum(np.floor(x).astype(int),n-1);j=np.minimum(np.floor(y).astype(int),n-i-1)
        j=np.maximum(j,0);a=x-i;b=y-j
        def at(k,l):
            k=np.clip(k,0,n);l=np.clip(l,0,n-k)
            return self.values[self.offset[face]+k*(n+1)-k*(k-1)//2+l]
        z=at(i,j);u=at(i+1,j);v=at(i,j+1)
        return np.where(a+b<=1,z+(u-z)*a+(v-z)*b,u*(1-b)+v*(1-a)+at(i+1,j+1)*(a+b-1)).clip(0,1)
