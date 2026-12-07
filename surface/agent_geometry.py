"""Measurements for a model-controlled agent. Anatomical labels come from the caller."""
import numpy as np

from .model import require
from .open_strip import strip_chart
from .sections import Curve, anchor, direction, nesting, section
from .topology import Patch
from .wrap import auto_spiral


def geometry_sample(patch,count,seed):
    require(1<=count<=512 and seed>=0 and len(patch.faces),"Sample count must be 1–512 on a nonempty patch")
    tri=patch.mesh.xyz[patch.tri]
    crosses=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(crosses,axis=1)/2
    require(area.sum()>0,"Patch has zero area")
    distribution=np.cumsum(area)
    rng=np.random.default_rng(seed)
    idx=np.searchsorted(distribution,(np.arange(count)+rng.random(count))*distribution[-1]/count,side="right")
    r=np.sqrt(rng.random(count));t=rng.random(count)
    weights=np.column_stack((1-r,r*(1-t),r*t))
    p=np.einsum("ij,ijk->ik",weights,tri[idx])
    center=np.average(tri.mean(axis=1),weights=area,axis=0)
    return {"area":float(area.sum()),"areaCentroid":center.tolist(),
            "samples":[{"xyz":xyz.tolist(),"face":int(f),"weights":w.tolist(),
                        "normal":n.tolist()} for xyz,f,w,n in zip(p,patch.faces[idx],weights,crosses[idx]/(2*area[idx,None]))]}


def fit_sphere(patch,axis,interval):
    """Pure geometric cap fit with residual and conditioning; it does not name or classify the fit."""
    lo,hi=map(float,interval)
    require(lo<hi,"Expected increasing fit stations")
    xyz=patch.mesh.xyz[patch.vertices];n=direction(axis)
    h=xyz@n;points=xyz[(h>=lo)&(h<=hi)]
    require(len(points)>=5,"Not enough vertices in this interval to fit a sphere")
    mean=points.mean(axis=0);centered=points-mean
    scale=float(np.linalg.norm(centered,axis=1).max())
    require(scale>0,"Collapsed fit interval")
    p=centered/scale
    design=np.column_stack((2*p,np.ones(len(p))))
    coeff,_,rank,singular=np.linalg.lstsq(design,np.sum(p*p,axis=1),rcond=None)
    require(rank==4,"Points do not determine a unique sphere")
    center=mean+scale*coeff[:3]
    distance=np.linalg.norm(points-center,axis=1)
    r=float(np.sqrt(np.mean(distance**2)))
    rms=float(np.sqrt(np.mean((distance-r)**2)))
    return {"vertices":len(points),"center":center.tolist(),"station":float(center@n),"radius":r,
            "rms":rms,"relativeRMS":rms/r,"condition":float(singular[0]/singular[-1]),
            "interval":[lo,hi],"interpretation":"Surface fit only; compare adjacent intervals and other hypotheses."}


def station_values(xyz, axis, guide=None):
    if guide is None:
        return xyz @ direction(axis)
    path = np.asarray(guide, dtype=float)
    require(path.ndim == 2 and path.shape[1] == 3 and len(path) >= 2 and np.isfinite(path).all(),
            "guide must contain at least two finite 3D points")
    steps = np.diff(path,axis=0)
    lengths = np.linalg.norm(steps,axis=1)
    require(np.all(lengths > 0), "Redundant centerline point")
    best = np.full(len(xyz),np.inf)
    station = np.zeros(len(xyz))
    distance = 0.
    for origin, step, length in zip(path,steps,lengths):
        delta = xyz-origin
        t = np.clip((delta @ step)/(length*length),0,1)
        residual = delta-t[:,None]*step
        squared = np.einsum("ij,ij->i",residual,residual)
        wins = squared < best
        station[wins] = distance+t[wins]*length
        best[wins] = squared[wins]
        distance += length
    return station


def profile(patch, axis, stations):
    require(0<len(stations)<=128,"Request 1–128 explicit stations per measurement")
    answer = []
    for h in stations:
        s = section(patch,axis,h)
        items = []
        for c in s.curves:
            points = np.array([a["xyz"] for a,b in c.segments]+[c.segments[-1][1]["xyz"]])
            items.append({"seedFace":c.segments[0][0]["face"],"closed":c.closed,
                          "perimeter":c.length,"bounds":[points.min(0).tolist(),points.max(0).tolist()]})
        answer.append({"station":h,"contours":items,"relationships":nesting(s)["relations"],
                       "coplanar":len(s.coplanar),"branches":len(s.branches)})
    return answer


def nearest_surface(patch, position):
    q = np.asarray(position,dtype=float)
    require(q.shape==(3,) and np.isfinite(q).all() and len(patch.faces),"Invalid point or empty patch")
    best = (np.inf,None,None)
    for begin in range(0,len(patch.faces),50000):
        ids = patch.faces[begin:begin+50000]
        tri = patch.mesh.xyz[patch.mesh.triangles[ids]]
        a,b,c = tri.transpose(1,0,2)
        ab,ac,aq = b-a,c-a,q-a
        def dot(i,j): return np.einsum("ij,ij->i",i,j)
        aa,bb,cc = dot(ab,ab),dot(ab,ac),dot(ac,ac)
        den = aa*cc-bb*bb
        valid = den>0
        denom = np.where(valid,den,1)
        u = (cc*dot(aq,ab)-bb*dot(aq,ac))/denom
        v = (aa*dot(aq,ac)-bb*dot(aq,ab))/denom
        candidates = [(np.column_stack((1-u-v,u,v)),valid & (u>=0) & (v>=0) & (u+v<=1))]
        for k in range(3):
            j=(k+1)%3
            e=tri[:,j]-tri[:,k]
            t=np.clip(dot(q-tri[:,k],e)/np.maximum(dot(e,e),1e-300),0,1)
            w=np.zeros((len(ids),3)); w[:,k]=1-t; w[:,j]=t
            candidates.append((w,np.ones(len(ids),dtype=bool)))
        for weights,valid in candidates:
            delta = np.einsum("ij,ijk->ik",weights,tri)-q
            dist = np.where(valid,dot(delta,delta),np.inf)
            i=int(np.argmin(dist))
            if dist[i]<best[0]:
                best=(float(dist[i]),int(ids[i]),weights[i].tolist())
    return anchor(patch.mesh,best[1],best[2])


def trace_band(patch, axis, support, limits, outward, turns, guide=None, *, open_seam=False, reverse_allowed=False):
    """Trace continuous stations on the UV cut. Support triangles only supply the underlying chart."""
    require(turns in (-1,1),"Supported winding is +1 or -1")
    slo,shi=map(float,support); lo,hi=map(float,limits)
    require(np.isfinite([slo,shi,lo,hi]).all() and slo<=lo<hi<=shi, "limits must lie inside support")
    mesh=patch.mesh
    values=station_values(mesh.xyz,axis,guide)
    centers=values[patch.tri].mean(axis=1)
    region=Patch(mesh,patch.faces[(centers>=slo)&(centers<=shi)])
    if region.parts[0]>1:
        candidates=[]
        for i in range(region.parts[0]):
            part=region.component(i)
            span=values[part.vertices]
            if span.min()<=lo and span.max()>=hi and (part.report["annulus"] or
                    (open_seam and part.report["manifold"] and part.report["chi"]==1)):candidates.append(part)
        if len(candidates)!=1:
            return None,{"status":"ambiguous_support" if candidates else "no_continuous_support",
                         "annularCandidates":[p.summary() for p in candidates[:8]],"components":region.parts[0],
                         "reason":"Choose a face set that contains one continuous ring surface."}
        region=candidates[0]
    long_axis=axis if guide is None else np.subtract(guide[-1],guide[0])
    lips=None;receipt={};actual_sign=turns
    try:
        if open_seam and not region.report["annulus"]:
            wrap,lips,receipt=strip_chart(region,values,limits,lambda xyz:station_values(xyz,axis,guide))
        else:
            wrap=auto_spiral(region,long_axis,outward,turns)
            if wrap.status!="ok":
                return None,{"status":wrap.status,**wrap.info,"supportFaces":len(region.faces)}
        frame=phase_frame(region,axis,outward,limits,guide,lips)
        if lips is None:
            curve=physical_spiral(wrap,values,frame,lo,hi,turns)
        else:
            curve,extra=open_course(wrap,values,frame,lo,hi,turns,reverse_allowed)
            actual_sign=extra["direction"]
            receipt.update(extra,seamPolicy="open_endpoints")
    except ValueError as e:
        return None,{"status":"ambiguous_physical_trace","reason":str(e),"supportFaces":len(region.faces)}
    wrap.curve=curve
    report={"status":"ok","supportFaces":len(region.faces),"turns":actual_sign,"limits":[lo,hi],**receipt,
            "length":curve.length,"segments":len(curve.segments),"start":curve.segments[0][0],"end":curve.segments[-1][1],
            "phaseFrame":frame,"maxJoinGap":max((float(np.linalg.norm(np.subtract(a[1]["xyz"],b[0]["xyz"])))
                          for a,b in zip(curve.segments,curve.segments[1:])),default=0.)}
    return wrap,report


def phase_frame(patch,axis,outward,limits,guide,lips=None):
    axis=direction(axis); out=direction(outward)
    if guide is None:
        radi=direction(out-axis*np.dot(out,axis));side=np.cross(axis,radi)
        stations=np.linspace(*limits,9)
        centers=[]
        for h in stations:
            data=section(patch,axis,h)
            require(not data.branches and not data.coplanar and len(data.curves)==1,
                    "Physical angle needs a unique section, or supply a measured centerline guide")
            c=data.curves[0]
            if lips is None:require(c.closed,"Physical angle needs closed sections")
            else:
                require(not c.closed and len(c.endpoints)==2,"Expected a section ending on the open lips")
                a,b=[(e["kind"],e["id"]) for e in c.endpoints]
                require((a in lips[0] and b in lips[1]) or (b in lips[0] and a in lips[1]),
                        "Section ends are not on opposite original boundary lips")
            xyz=np.array([a["xyz"] for a,b in c.segments]+[c.segments[-1][1]["xyz"]])
            x,y=xyz@radi,xyz@side
            centers.append(axis*h+radi*((x.min()+x.max())/2)+side*((y.min()+y.max())/2))
        tangents=np.tile(axis,(len(stations),1))
    else:
        centers=np.asarray(guide,float)
        steps=np.diff(centers,axis=0);length=np.linalg.norm(steps,axis=1)
        directions=steps/length[:,None];stations=np.r_[0,np.cumsum(length)]
        tangents=np.vstack((directions[0],directions[:-1]+directions[1:],directions[-1]))
        require(np.all(np.linalg.norm(tangents,axis=1)>1e-9),"Centerline reverses at a joint")
        tangents/=np.linalg.norm(tangents,axis=1)[:,None]
    radial=[direction(out-tangents[0]*np.dot(out,tangents[0]))]
    for prev,nxt in zip(tangents,tangents[1:]):
        k=np.cross(prev,nxt);c=np.dot(prev,nxt)
        require(c>-.999999,"Cannot transport frame across a reversed centerline")
        r=radial[-1]
        rotated=r+np.cross(k,r)+np.cross(k,np.cross(k,r))/(1+c)
        radial.append(direction(rotated-nxt*np.dot(rotated,nxt)))
    return {"stations":stations.tolist(),"centers":np.asarray(centers).tolist(),"radial":np.asarray(radial).tolist(),
            "side":np.cross(tangents,radial).tolist()}


def angular_corners(mesh,faces,bases,field,frame):
    vertices=mesh.triangles[faces]
    b=bases[np.arange(len(faces))%len(bases)]
    h=np.einsum("fij,fj->fi",b,field[vertices])
    xyz=np.einsum("fij,fjk->fik",b,mesh.xyz[vertices])
    sta=frame["stations"]
    def interpolate(k):
        data=np.asarray(frame[k],float)
        return np.stack([np.interp(h,sta,data[:,i]) for i in range(3)],axis=-1)
    vec=xyz-interpolate("centers")
    r=np.sum(vec*interpolate("radial"),axis=-1);s=np.sum(vec*interpolate("side"),axis=-1)
    require(np.all(r*r+s*s>1e-20),"Centerline intersects a chart vertex")
    phi=np.arctan2(s,r)/(2*np.pi)
    # Local angular coordinates may differ by whole turns on opposite sides of an angular cut.
    phi=phi[:,:1]+((phi-phi[:,:1]+.5)%1-.5)
    require(np.all(np.ptp(phi,axis=1)<.5+1e-9),"A triangle spans too much of an angular cross-section")
    return h,phi


def physical_spiral(wrap,field,frame,lo,hi,turns):
    mesh=wrap.mesh;faces=wrap.faces;bases=wrap.bases
    h,phi=angular_corners(mesh,faces,bases,field,frame)
    return trace_coordinates(wrap,(h-lo)/(hi-lo),phi,0,turns,range(-2,3))


def surface_address(mesh,pt):
    face=pt["face"]
    used=np.flatnonzero(np.asarray(pt["weights"])>1e-7)
    if len(used)==3:return ("face",face)
    if len(used)==1:return ("vertex",int(mesh.triangles[face,used[0]]))
    missing=3-int(used.sum())
    return ("edge",int(mesh.edge_ids[face,(missing+1)%3]))


def trace_coordinates(wrap,s,phi,vstart,vend,tiles):
    mesh=wrap.mesh;faces=wrap.faces;bases=wrap.bases
    valid_range=(s.min(1)<=1+1e-10)&(s.max(1)>=-1e-10)
    basis=bases[np.arange(len(faces))%len(bases)]
    dx1=s[:,1]-s[:,0];dx2=s[:,2]-s[:,0];dy1=phi[:,1]-phi[:,0];dy2=phi[:,2]-phi[:,0]
    det=dx1*dy2-dx2*dy1
    good=valid_range&(np.abs(det)>1e-14);safe=np.where(good,det,1)
    def bary(x,y):
        u=((x-s[:,0])*dy2-(y-phi[:,0])*dx2)/safe
        v=(dx1*(y-phi[:,0])-dy1*(x-s[:,0]))/safe
        return np.column_stack((1-u-v,u,v))
    spans=[]
    for tile in tiles:
        start=bary(0,tile+vstart);delta=bary(1,tile+vend)-start
        a=np.zeros(len(faces));b=np.ones(len(faces));ok=good.copy()
        for j in range(3):
            d=delta[:,j];flat=np.abs(d)<1e-13
            cross=-start[:,j]/np.where(flat,1,d)
            ok &= ~flat|(start[:,j]>=-1e-10)
            a=np.where(d>1e-13,np.maximum(a,cross),a)
            b=np.where(d< -1e-13,np.minimum(b,cross),b)
        for i in np.flatnonzero(ok&(b>a+1e-11)):
            spans.append((float(a[i]),float(b[i]),int(i),start[i],delta[i]))
    spans.sort(key=lambda t:(t[0],-t[1],t[2]))
    chain=[];progress=0.;previous=None
    eps=max(1.,np.ptp(mesh.xyz[mesh.triangles[faces]].reshape(-1,3),axis=0).max())*2e-7
    def sample(span,t):
        _,_,i,w,d=span
        weights=np.maximum((w+t*d)@basis[i],0)
        return anchor(mesh,int(faces[i]),weights/weights.sum())
    for span in spans:
        a,b,*_=span
        if a<progress-1e-8 and previous is not None:
            mid=(max(a,previous[0])+min(b,progress))/2
            if mid>=previous[0] and mid<=b:
                require(np.linalg.norm(np.subtract(sample(span,mid)["xyz"],sample(previous,mid)["xyz"]))<eps,
                        "Multiple surface positions at one angular station")
        if b<=progress+1e-10:continue
        require(a<=progress+1e-7,"The support patch does not cover all angular stations")
        p,q=sample(span,progress),sample(span,b)
        if chain:
            prev=chain[-1][1]
            require(np.linalg.norm(np.subtract(prev["xyz"],p["xyz"]))<eps and
                    (prev["face"]==p["face"] or surface_address(mesh,prev)==surface_address(mesh,p)),
                    "The angular path crosses disconnected surface addresses")
        chain.append([p,q]);progress=b;previous=span
    require(chain and abs(progress-1)<1e-7,"Incomplete physical winding; adjust support or centerline")
    return Curve(False,chain,[{"point":chain[0][0]},{"point":chain[-1][1]}])


def measured_turns(curve,mesh,field,frame):
    anchors=[p for p,q in curve.segments]+[curve.segments[-1][1]]
    faces=np.array([p["face"] for p in anchors]);weights=np.array([p["weights"] for p in anchors])
    h=np.einsum("ij,ij->i",weights,field[mesh.triangles[faces]])
    def at(key):
        values=np.array(frame[key]);return np.column_stack([np.interp(h,frame["stations"],col) for col in values.T])
    delta=np.array([p["xyz"] for p in anchors])-at("centers")
    angle=np.unwrap(np.arctan2(np.sum(delta*at("side"),axis=1),np.sum(delta*at("radial"),axis=1)))
    return float((angle[-1]-angle[0])/(2*np.pi))


def open_course(wrap,field,frame,lo,hi,turns,reverse_allowed):
    """Travel across the interior of the disk, never re-entering it via a coincident boundary."""
    bases=wrap.bases[np.arange(len(wrap.faces))%len(wrap.bases)]
    h=np.einsum("fij,fj->fi",bases,field[wrap.mesh.triangles[wrap.faces]])
    axial=(h-lo)/(hi-lo)
    available={}
    for sign in ((turns,-turns) if reverse_allowed else (turns,)):
        v0=0. if sign==1 else 1.
        def candidate(fraction):
            v1=v0+sign*fraction
            c=trace_coordinates(wrap,axial,wrap.uv[:,:,1],v0,v1,[0])
            return c,measured_turns(c,wrap.mesh,field,frame),v1
        curve,angle,v1=candidate(1.)
        available[sign]=angle
        if abs(angle-sign)>.002:
            if angle*sign<1.:continue
            a,b=0.,1.
            for _ in range(17):
                mid=(a+b)/2
                curve,angle,v1=candidate(mid)
                if abs(angle-sign)<=.0005:break
                if angle*sign>1.:b=mid
                else:a=mid
        if abs(angle-sign)<=.002:
            return curve,{"direction":sign,"measuredTurns":angle,"transverseStart":v0,"transverseEnd":v1,
                          "joinsOnOriginalTopology":True,"crossSeamJumps":0}
    raise ValueError(f"The open strip cannot reach a full turn in the allowed direction(s): {available}")
