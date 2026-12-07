"""Post-run z-buffer-independent visibility audit of the real GLB, sampled by physical ink area."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from surface import asset
from surface.agent import Session
from surface.agent_geometry import station_values
from surface.export import METRES,basis_matrix
from surface.material import raster_field


def check(folder,blender):
    session=Session(folder); rev=session.header()["revision"];mesh=asset.load(session.snapshot(rev))
    score=json.loads((session.folder/f"score-rev-{rev:03}.json").read_text(encoding="utf-8"))
    final=score["finalDelivery"]
    if not final["file"]:return
    paint=mesh.records[final["paint"]]["value"]
    ch=mesh.records[paint["chart"]]["value"];intent=mesh.records[paint["winding"]+"_intent"]["value"]
    size=paint["size"];alpha=np.asarray(Image.open(BytesIO(paint["mask"])),float)/255
    field=station_values(mesh.xyz,intent["axis"],intent.get("guide"))
    _,owner=raster_field(ch,mesh,field,size)
    uv=ch["cornerUV"];faces=ch["faces"];bases=ch["cornerWeightsPattern"]
    xyz=np.einsum("fij,fjk->fik",bases[np.arange(len(uv))%len(bases)],mesh.xyz[mesh.triangles[faces]])
    u,v=(uv[:,1:]-uv[:,:1]).transpose(1,0,2)
    det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    ratios=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)/abs(det)
    ink=np.flatnonzero(alpha.ravel()>0)
    cdf=np.cumsum(alpha.ravel()[ink]*ratios[owner.ravel()[ink]])
    rng=np.random.default_rng(13157);n=2048
    pick=ink[np.searchsorted(cdf,(np.arange(n)+rng.random(n))*cdf[-1]/n)]
    row,col=np.divmod(pick,size);tri=owner[row,col]
    at=np.c_[(col+.5)/size,1-(row+.5)/size]-uv[tri,0]
    b=(at[:,0]*v[tri,1]-at[:,1]*v[tri,0])/det[tri]
    c=(u[tri,0]*at[:,1]-u[tri,1]*at[:,0])/det[tri]
    points=np.einsum("ij,ijk->ik",np.c_[1-b-c,b,c],xyz[tri])
    gltf=points@basis_matrix(mesh.meta).T*METRES[mesh.meta["unit"]]
    with tempfile.TemporaryDirectory() as td:
        pts=Path(td)/"points.npy";np.save(pts,gltf[:,[0,2,1]]*[1,-1,1])
        out=session.folder/"exterior-visibility.json"
        p=subprocess.run([blender,"--background","--factory-startup","--python-exit-code","1","--python",
                  Path(__file__).parent/"interop/visibility.py","--",session.folder/"exports"/final["file"],pts,out],
                  capture_output=True,text=True,errors="replace",timeout=120)
        if p.returncode:raise RuntimeError((p.stdout+p.stderr)[-1800:])
        print(out.read_text(encoding="utf-8"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("session");p.add_argument("--blender",required=True)
    args=p.parse_args();check(args.session,args.blender)
