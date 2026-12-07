"""Geometry-only distal reach measurements across disconnected hand, finger and garment pieces."""
import numpy as np
from scipy.spatial import cKDTree

from .model import require
from .sections import direction


def paired_plane(domain,patch,axis,radius):
    counts=np.bincount(domain.parts[1],minlength=domain.parts[0])
    if len(counts)<2 or len(patch.faces)==len(domain.faces):return None
    points=patch.mesh.xyz[patch.vertices]
    center=points.mean(axis=0)
    scale=max(float(np.linalg.norm(np.ptp(points,axis=0))),1e-10)
    sample=points[np.linspace(0,len(points)-1,min(256,len(points)),dtype=int)]
    possible=np.flatnonzero((counts>=.55*len(patch.faces))&(counts<=1.8*len(patch.faces)))
    possible=possible[np.argsort(np.abs(counts[possible]-len(patch.faces)),kind="stable")[:32]]
    fits=[]
    for i in possible:
        other=domain.component(int(i));q=patch.mesh.xyz[other.vertices]
        c=q.mean(axis=0);delta=center-c;d=np.linalg.norm(delta)
        if d<2*radius:continue
        n=delta/d
        if abs(float(n@axis))<.25:continue
        midpoint=(center+c)/2
        reflected=sample-2*((sample-midpoint)@n)[:,None]*n
        distances=cKDTree(q).query(reflected)[0]
        median,high=np.quantile(distances,[.5,.9])
        if median/scale<=.025 and high/scale<=.05:
            fits.append((float(high),int(i),midpoint,n))
    if not fits:return None
    fits.sort(key=lambda x:x[0])
    high,idx,origin,n=fits[0]
    if len(fits)>1:
        h2,_,o2,n2=fits[1]
        if h2<=high+.04*radius and (abs(np.dot(n,n2))<.96 or abs(np.dot(o2-origin,n))>.15*radius):
            return None
    return dict(origin=origin.tolist(),normal=n.tolist(),counterpartComponent=idx,p90Error=high)


def distal_reach(domain,patch,shoulder,axis,tip,uncertainty=0):
    d=direction(axis)
    origin=np.asarray(shoulder,float);tip=np.asarray(tip,float)
    require(origin.shape==tip.shape==(3,) and np.isfinite([*origin,*tip,uncertainty]).all() and uncertainty>=0,
            "Expected finite shoulder/tip positions and nonnegative uncertainty")
    guess=float((tip-origin)@d)
    require(guess>0,"The hand must be distal to the shoulder along the chosen direction")
    local=patch.mesh.xyz[patch.vertices]-origin
    h=local@d;mid=(h>.12*guess)&(h<.7*guess)
    if mid.sum()<4:return {"status":"insufficient_shaft_geometry","provided":tip.tolist()}
    radial=np.linalg.norm(local[mid]-h[mid,None]*d,axis=1)
    radius=float(np.clip(np.quantile(radial,.8),.0125*guess,.20*guess))
    plane=paired_plane(domain,patch,d,radius)
    mesh=patch.mesh
    delta=mesh.xyz-origin
    stations=delta@d;dist=np.linalg.norm(delta-stations[:,None]*d,axis=1)
    # Look through multiple surface pieces; a palm, digits or glove may have distinct indices.
    keep=(stations>.65*guess)&(dist<1.8*radius)
    vid=np.flatnonzero(keep)
    if not len(vid):return {"status":"no_distal_surface","provided":tip.tolist()}
    if plane:
        normal=np.array(plane["normal"]);base=np.array(plane["origin"])
        reflected=mesh.xyz[vid]-2*((mesh.xyz[vid]-base)@normal)[:,None]*normal
        errors=cKDTree(mesh.xyz).query(reflected)[0]
        vid=vid[errors<=max(.12*radius,2*plane["p90Error"],1e-7*guess)]
    windows=[]
    for factor in (.85,1.25,1.8):
        candidates=vid[dist[vid]<=factor*radius]
        if not len(candidates):continue
        far=float(stations[candidates].max())
        closest=candidates[stations[candidates]>=far-max(1e-9*guess,1e-9)]
        idx=int(closest[np.argmin(dist[closest])])
        sorted_stations=np.sort(stations[candidates])
        windows.append({"radius":factor*radius,"vertices":len(candidates),"vertex":idx,"xyz":mesh.xyz[idx].tolist(),
                        "reach":far,"largestSampleGap":float(np.diff(sorted_stations).max(initial=0))})
    if not windows:return {"status":"no_mirrored_terminal_evidence","plane":plane,"provided":tip.tolist()}
    best=windows[-1]
    # Agreement over the two larger radii limits a single off-axis prop's influence.
    difference=abs(best["reach"]-windows[-2]["reach"]) if len(windows)>1 else guess
    stable=(len(windows)>=2 and difference<=max(.35*radius,.025*guess) and
            best["largestSampleGap"]<=max(1.6*radius,.10*guess))
    supported=bool(stable and plane)
    return {"status":"bilateral_envelope" if supported else "candidates_only","provided":tip.tolist(),
            "providedReach":guess,"shaftRadius":radius,"mirror":plane,"windows":windows,"surfaceTip":best["xyz"],
            "observedDifference":float(best["reach"]-guess),"stableAcrossWidths":bool(stable),
            "useMeasuredTip":bool(supported and abs(best["reach"]-guess)>max(.25*radius,.025*guess,uncertainty)),
            "tipUncertainty":max(float(uncertainty),float(difference),.025*radius,plane["p90Error"] if plane else 0),
            "interpretation":"A bilateral geometric endpoint; symmetric equipment and non-straight fingers can still be ambiguous."}
