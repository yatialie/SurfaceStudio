"""Measure a decoration from an upper face, across real bevel faces, onto the front."""
import hashlib
import numpy as np

from .model import require
from .prop_geometry import frame, millimetres
from .sections import section
from .topology import Patch


def contact_lines(patch,lines,up,front,tolerance):
    from .prop_geometry import geometry
    geo=geometry(patch.mesh);runs=[]
    for base,closed in lines:
        n=len(base)
        if not n:continue
        chain=base*2 if closed else base
        p=np.asarray([a["xyz"] for a,b in chain]);q=np.asarray([b["xyz"] for a,b in chain])
        d=q-p;norm=np.maximum(np.linalg.norm(d,axis=1),1e-100)
        top=(d@front/norm>.999)&(geo["normals"][[a["face"] for a,b in chain]]@up>.999)
        for i in range(n):
            if not top[i] or ((i or closed) and top[i-1]):continue
            j=i+1
            while j<len(chain) and j<i+n and top[j]:j+=1
            runs.append((chain[i:j],chain[i:min(i+n,len(chain))],int(geo["component"][chain[i][0]["face"]])))
    out=[]
    for before,_,left in runs:
        for _,after,right in runs:
            if left==right:continue
            a=np.array(before[-1][1]["xyz"]);b=np.array(after[0][0]["xyz"])
            if np.linalg.norm(a-b)<=tolerance:out.append((before+after,False))
    return out


def slice_course(patch,right,up,front,station,top,drop,contact=False):
    cut=section(patch,right,station);lines=[]
    for curve in cut.curves:
        lines.extend(((curve.segments,curve.closed),([[b,a] for a,b in reversed(curve.segments)],curve.closed)))
    if contact:lines=contact_lines(patch,lines,up,front,.0001/millimetres(patch.mesh))
    candidates=[]
    for base,closed in lines:
            n=len(base)
            if n<3:continue
            line=base*3 if closed else base
            p=np.asarray([a["xyz"] for a,b in line]);q=np.asarray([b["xyz"] for a,b in line])
            lens=np.linalg.norm(q-p,axis=1);delta=(q-p)/np.maximum(lens[:,None],1e-100)
            dx=delta@front;dy=-delta@up
            flat=dx>.993;vertical=dy>.993
            sums=np.r_[0,np.cumsum(lens)]
            for i in range(n if closed else 0,2*n if closed else n-1):
                if not flat[i] or flat[i+1]:continue
                j=i+1
                while j<len(line) and j-i<n and not vertical[j] and dx[j]>-.12 and dy[j]>-.12:j+=1
                if j>=len(line) or j-i>=n or not vertical[j] or j==i+1:continue
                # At least one native inclined segment, excluding a sharp 90 degree crease.
                if not np.any((dx[i+1:j]>.09)&(dy[i+1:j]>.09)):continue
                start=sums[i+1]-top;end=sums[j]+drop
                first=np.searchsorted(sums,start,side="right")-1
                last=np.searchsorted(sums,end,side="left")-1
                if first<0 or last>=len(line) or last-first>=n or not flat[first:i+1].all() or not vertical[j:last+1].all():continue
                pieces=[]
                for k in range(first,last+1):
                    a,b=line[k];l=lens[k]
                    if l<=0:continue
                    ta=max(0.,(start-sums[k])/l);tb=min(1.,(end-sums[k])/l)
                    if tb-ta<=1e-10:continue
                    wa=np.array(a["weights"]);d=np.array(b["weights"])-wa
                    pieces.append({"face":a["face"],"a":(wa+ta*d).tolist(),"b":(wa+tb*d).tolist(),
                                   "s0":float(max(start,sums[k])-start),"s1":float(min(end,sums[k+1])-start),
                                   "zone":"top" if k<=i else "front" if k>=j else "bevel"})
                score=float(q[i]@(up+front))
                candidates.append((score,pieces,float(sums[j]-sums[i+1])))
    require(candidates,"No continuous top–bevel–front course at that station and length. Check region, axes, top run or front drop.")
    _,pieces,arc=max(candidates,key=lambda k:k[0])
    return pieces,arc


def certify_contact(target,profiles,right,up,station,half,scale):
    from .prop_geometry import geometry
    mesh=target.mesh;g=geometry(mesh);ids=g["component"];links=[];joins=[]
    for pieces,_ in profiles:
        changes=[(a,b) for a,b in zip(pieces,pieces[1:]) if ids[a["face"]]!=ids[b["face"]]]
        require(len(changes)==1,"Expected one identifiable contact on every witness line")
        a,b=changes[0]
        links.append((int(ids[a["face"]]),int(ids[b["face"]])))
        pa=np.asarray(a["b"])@g["corners"][a["face"]];pb=np.asarray(b["a"])@g["corners"][b["face"]]
        require(a["zone"]==b["zone"]=="top" and np.linalg.norm(pa-pb)*scale<=.0001,"Physical gap at the surface transfer")
        joins.append(pa)
    require(len(set(links))==1,"The three profiles cross different parts")
    origin=joins[0];bound=0.;evidence=[]
    for component in links[0]:
        ids_here=target.faces[(ids[target.faces]==component)&(g["normals"][target.faces]@up>.999)]
        edges=np.unique(mesh.edge_ids[ids_here]);ends=mesh.xyz[mesh.data["edges"][edges]]-origin
        t=ends@right;err=np.linalg.norm(ends-t[:,:,None]*right,axis=2).max(1)*scale
        eligible=np.flatnonzero((err<=.0001)&(t.max(1)>-half)&(t.min(1)<half))
        end=-half;chain=[]
        for i in sorted(eligible,key=lambda k:float(t[k].min())):
            lo,hi=sorted(t[i])
            if lo>end+.0001/scale:break
            if hi>end:
                end=hi;chain.append(int(edges[i]));bound=max(bound,float(err[i]))
            if end>=half-.0001/scale:break
        require(end>=half-.0001/scale and chain,"The contact does not span the complete physical width")
        evidence.append(chain)
    require(not set(evidence[0])&set(evidence[1]),"Expected distinct native contact edges")
    return {"components":list(links[0]),"edgeChains":evidence,"widthMm":half*2*scale,
            "maxLineDeviationMm":bound,"maxWitnessGapMm":.0001,"weldedVertices":0}


def course(patch,region,up,front,across,width_mm,top_mm,front_mm,contact=False):
    require(region.get("kind")=="surface-region/1","Expected a surface-region")
    mesh=patch.mesh;target=Patch(mesh,region["faces"]);scale=millimetres(mesh)
    right,up,front=frame(up,front)
    require(0<across<1 and min(width_mm,top_mm,front_mm)>0,"Invalid physical ribbon dimensions or width fraction")
    coords=mesh.xyz[target.vertices]@right;station=float(coords.min()+across*np.ptp(coords))
    half=width_mm/(2*scale)
    require(coords.min()<station-half<station+half<coords.max(),"Ribbon exceeds the part width")
    profiles=[]
    for offset in (0,-half,half):
        pieces,arc=slice_course(target,right,up,front,station+offset,top_mm/scale,front_mm/scale,contact)
        profiles.append((pieces,arc))
    pieces,arc=profiles[0]
    def endpoints(path):
        return np.array([np.asarray(s[k])@mesh.xyz[mesh.triangles[s["face"]]] for s,k in ((path[0],"a"),(path[-1],"b"))])
    center=endpoints(pieces)
    # A single transverse coordinate is appropriate only for a locally extruded lip.
    errors=[np.linalg.norm(endpoints(side)-center-shift*right,axis=1).max()*scale
            for (side,_),shift in zip(profiles[1:],(-half,half))]
    require(max(errors)<max(.15,width_mm*.04) and max(abs(a-arc)*scale for _,a in profiles)<max(.15,width_mm*.04),
            "Cross-bevel profile varies over this width; choose a narrower or straighter surface")
    support=hashlib.sha256(np.asarray(target.faces,dtype="<u4").tobytes()).hexdigest()
    joint={"contact":certify_contact(target,profiles,right,up,station,half,scale)} if contact else {}
    return {"kind":"edge-course/1",**joint,"supportDigest":support,"axis":right.tolist(),"up":up.tolist(),"front":front.tolist(),"station":station,
            "widthMm":width_mm,"topMm":top_mm,"frontMm":front_mm,"bevelArcMm":arc*scale,
            "lengthMm":pieces[-1]["s1"]*scale,"edgeProfileMismatchMm":float(max(errors)),
            "segments":pieces,"sideWitnesses":[s for s,_ in profiles[1:]]}
