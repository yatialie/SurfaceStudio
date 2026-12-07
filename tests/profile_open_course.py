"""Profile a full boundary-aware spiral on a real indexed disk, without a precomputed chart."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from surface.agent_geometry import trace_band
from surface.model import triangle_mesh
from surface.topology import Patch
from tests.profile_runtime import peak_mib


def measure(n,rows):
    ids=np.arange(n+1)%n
    phi,z=np.meshgrid(2*np.pi*ids/n,np.linspace(0,1,rows+1))
    xyz=np.stack((np.cos(phi),np.sin(phi),z),axis=-1).reshape(-1,3)
    a=np.arange(rows)[:,None]*(n+1)+np.arange(n)
    b=a+1
    faces=np.stack((a,b,b+n+1,a,b+n+1,a+n+1),axis=-1).reshape(-1,3)
    patch=Patch(triangle_mesh(xyz,faces))
    start=time.perf_counter()
    w,r=trace_band(patch,[0,0,1],[0,1],[.113,.873],[1,0,0],1,open_seam=True)
    elapsed=time.perf_counter()-start
    assert r["status"]=="ok" and abs(r["measuredTurns"]-1)<.002 and r["crossSeamJumps"]==0,r
    return dict(vertices=len(xyz),triangles=len(faces),seconds=round(elapsed,3),peakMiB=peak_mib(),
                segments=len(w.curve.segments),measuredTurns=r["measuredTurns"],seamEdgesWelded=r["sourceEdgesWelded"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--radial",type=int,default=512);p.add_argument("--rows",type=int,default=256)
    p.add_argument("--report",type=Path)
    a=p.parse_args();r=measure(a.radial,a.rows)
    if a.report:a.report.write_text(json.dumps(r,indent=2),encoding="utf-8")
    print(json.dumps(r))
