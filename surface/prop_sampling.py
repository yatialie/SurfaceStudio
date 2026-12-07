"""Sample the baked physical ribbon at the declared runtime mip on its original support."""
from io import BytesIO

import numpy as np
from PIL import Image

from .prop_geometry import millimetres


def rail_evidence(mesh,atlas,paint,route,target):
    contract=atlas.get("sampling")
    if not contract:return None
    scale=millimetres(mesh);centers=[];zones=[]
    for s in route["segments"]:
        p,q=[np.asarray(s[k])@mesh.xyz[mesh.triangles[s["face"]]] for k in ("a","b")]
        n=max(4,min(2048,int(np.ceil(np.linalg.norm(q-p)*scale/.5))))
        centers.extend(p+((np.arange(n)+.5)/n)[:,None]*(q-p));zones.extend([s["zone"]]*n)
    axis=np.asarray(route["axis"])*(.41*route["widthMm"]/scale)
    pos=np.asarray(centers);probes=np.stack((pos-axis,pos+axis),axis=1).reshape(-1,3)
    tex=np.zeros((len(probes),2));dist=np.full(len(probes),np.inf)
    faces=atlas["faces"];tri=mesh.xyz[mesh.triangles[faces]];ref=atlas["refinedRows"]
    tri[ref]=atlas["cornerBarycentric"]@tri[ref]
    tol=max(.001,route["edgeProfileMismatchMm"]+.002)/scale
    lo=tri.min(1)-tol;hi=tri.max(1)+tol
    mask=np.isin(faces,target["faces"])&np.all(hi>=probes.min(0),axis=1)&np.all(lo<=probes.max(0),axis=1)
    for cell in np.flatnonzero(mask):
        selected=np.flatnonzero(np.all((probes>=lo[cell])&(probes<=hi[cell]),axis=1))
        if not len(selected):continue
        a,b,c=tri[cell];basis=np.stack((b-a,c-a))
        w=(probes[selected]-a)@np.linalg.pinv(basis.T).T
        gap=np.linalg.norm(a+w@basis-probes[selected],axis=1)
        ok=(w.min(1)>=-2e-6)&(w.sum(1)<=1+2e-6)&(gap<dist[selected])&(gap<=tol)
        row=selected[ok];uv=atlas["cornerUV"][cell]
        tex[row]=uv[0]+w[ok]@(uv[1:]-uv[0]);dist[row]=gap[ok]
    size=contract["targetSize"]
    img=Image.open(BytesIO(paint["mask"])).convert("L").resize((size,size),Image.Resampling.BOX)
    values=np.asarray(img,float)/255;tex[:,1]=1-tex[:,1]
    xy=np.clip(tex*size-.5,0,size-1);i=np.floor(xy).astype(int);u,v=(xy-i).T;x,y=i.T
    x1=(x+1).clip(max=size-1);y1=(y+1).clip(max=size-1)
    sample=(1-v)*((1-u)*values[y,x]+u*values[y,x1])+v*((1-u)*values[y1,x]+u*values[y1,x1])
    seen=((sample>=.45)&np.isfinite(dist)).reshape(-1,2).all(1)
    rates={z:float(seen[np.array(zones)==z].mean()) for z in ("top","bevel","front")}
    return {"mipSize":size,"stations":len(pos),"bothRailsByZone":rates,"unresolvedProbes":int(np.isinf(dist).sum()),
            "measuredOn":"filtered decoration mask","passed":min(rates.values())>=.99 and bool(contract["budgetMet"])}
