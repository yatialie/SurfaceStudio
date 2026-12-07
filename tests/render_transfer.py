"""Render the independently scored final export; never generate or select a new drawing."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from surface import asset
from surface.agent import Session
from surface.agent_geometry import station_values
from surface.export import basis_matrix
from surface.sections import direction


def render(folder,fixture,blender):
    s=Session(folder);rev=s.header()["revision"];m=asset.load(s.snapshot(rev))
    score=json.loads((s.folder/f"score-rev-{rev:03}.json").read_text(encoding="utf-8"))
    target=score["finalDelivery"]
    if not target["file"]:return
    p=m.records[target["paint"]]["value"];intent=m.records[p["winding"]+"_intent"]["value"]
    frame=intent["report"]["phaseFrame"];steps=frame["stations"]
    seg=m.records[p["winding"]+"_path"]["value"]["anchors"]
    a=np.array([s[0]["xyz"] for s in seg]);b=np.array([s[1]["xyz"] for s in seg])
    lengths=np.linalg.norm(b-a,axis=1);cs=np.r_[0,np.cumsum(lengths)]
    def blender_world(v):
        x,y,z=basis_matrix(m.meta)@v
        return [x,-z,y]
    def radial(fraction):
        distance=cs[-1]*fraction;i=min(len(a)-1,np.searchsorted(cs[1:],distance))
        q=a[i]+(b[i]-a[i])*(distance-cs[i])/lengths[i]
        h=station_values(q[None],intent["axis"],intent.get("guide"))[0]
        c=np.array([np.interp(h,steps,x) for x in np.array(frame["centers"]).T])
        return blender_world(direction(q-c)+.13*direction(intent["axis"]))
    full={"mage":[.12,-1,.08],"seed":[1,.12,.08],"twist":[-1,.12,.08]}[fixture]
    views={"whole":full,"detail":radial(.13),"reverse":radial(.56)}
    path=s.folder/"inspection-views.json";path.write_text(json.dumps(views),encoding="utf-8")
    script=Path(__file__).parent/"interop/paint_blender.py"
    logfile=s.folder/"blender-import.log"
    with logfile.open("w",encoding="utf-8") as log:
        res=subprocess.run([blender,"-b","--factory-startup","--python-exit-code","1","--python",script,"--",
                            s.folder/"exports"/target["file"],s.folder/"blender-detail.png",s.folder/"blender.json",path],
                           stdout=log,stderr=subprocess.STDOUT,timeout=180)
    if res.returncode:raise RuntimeError(logfile.read_text(encoding="utf-8",errors="replace")[-1800:])
    info=json.loads((s.folder/"blender.json").read_text(encoding="utf-8"))
    assert info["importedPolygons"]==score["verifiedExports"][target["file"]]["triangles"]
    print(json.dumps(info,ensure_ascii=True))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("session");p.add_argument("--fixture",required=True)
    p.add_argument("--blender",required=True);a=p.parse_args();render(a.session,a.fixture,a.blender)
