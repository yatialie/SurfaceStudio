"""Deterministic pose replay and reference cross-sections, separate from the five cold model runs."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from surface.agent import Session
from surface.importers import read_obj
from surface.topology import Patch
from tests.prop_holdout import CASES, CLI, OUT, dump
from tests.prop_holdout_score import delivered


def profiles():
    for name,spec in CASES.items():
        folder=OUT/name;info=json.loads((folder/"sealed/source.json").read_text(encoding="utf-8"))
        mesh=read_obj(folder/"source"/Path(spec.entry).name)
        canonical=(mesh.xyz-info["originSource"])*info["unitScaleMm"];tri=canonical[mesh.triangles]
        labels=Patch(mesh).parts[1];rows=np.isin(labels,spec.top)
        lo=tri[rows].min(axis=(0,1));hi=tri[rows].max(axis=(0,1));report=[]
        for fraction in (.6431,.76129,.87917,.9213):
            cut=lo[0]+fraction*(hi[0]-lo[0]);pieces=[]
            for component in spec.top:
                points=tri[labels==component];d=points[:,:,0]-cut
                points=points[(d.min(1)<0)&(d.max(1)>0)];segments=[]
                for p in points:
                    ends=[]
                    for i in range(3):
                        a,b=p[i],p[(i+1)%3]
                        if (a[0]-cut)*(b[0]-cut)<0:ends.append(a+(b-a)*(cut-a[0])/(b[0]-a[0]))
                    if len(ends)==2:segments.append(ends)
                pairs=np.asarray(segments);dz=np.diff(pairs[:,:,2],axis=1)[:,0];dy=np.diff(pairs[:,:,1],axis=1)[:,0]
                along=np.linalg.norm(pairs[:,1]-pairs[:,0],axis=1)
                horizontal=np.all(abs(pairs[:,:,1]-hi[1])<.02,axis=1)
                vertical=np.all(abs(pairs[:,:,2]-hi[2])<.02,axis=1)
                slope=(abs(dy)>.02)&(abs(dz)>.02)&(dy*dz<0)&(pairs[:,:,2].min(1)>hi[2]-25)&(pairs[:,:,1].min(1)>hi[1]-25)
                top_range=pairs[horizontal,:,2]
                pieces.append({"component":component,"flatUpperMm":float(along[horizontal].sum()),
                               "flatUpperDepthRangeMm":[float(top_range.min()),float(top_range.max())] if len(top_range) else [],
                               "inclinedFrontCornerMm":float(along[slope].sum()),"flatFrontMm":float(along[vertical].sum())})
            report.append({"rightFraction":fraction,"sourceComponents":pieces})
        native=Patch(mesh)
        common=None
        if len(spec.top)==2:
            first,second=[native.component(k) for k in spec.top]
            common=len(np.intersect1d(first.incidence[0],second.incidence[0]))
        dump(folder/"reference-profiles.json",{"cuts":report,"nativeEdgesSharedByTopComponents":common})


def replay():
    folder=OUT/"paired-replay";folder.mkdir(exist_ok=True)
    original=Session(OUT/"A/session");a=original.read();source_mesh=original.load_mesh(a)
    ref=json.loads((OUT/"D/sealed/source.json").read_text(encoding="utf-8"))
    rot=np.array(ref["basis"]);offset=np.array(ref["translationMm"])
    def cli(*args):
        call=subprocess.run([CLI,*map(str,args)],capture_output=True,env={**os.environ,"PYTHONIOENCODING":"utf-8"})
        if call.returncode:raise RuntimeError((call.stderr+call.stdout).decode("utf-8",errors="replace"))
        return json.loads(call.stdout.decode("utf-8-sig"))
    dst=folder/"session"
    assert not (dst/"session.json").exists()
    cli("agent","new",OUT/"D/input/anonymous.surfasset",dst,"--task","Controlled replay of A's exact design under a known rigid transform.")
    art_map={};params=folder/"call.json"
    for e in a["events"]:
        key=e["tool"]
        if not e["ok"] or key not in {"bind_prop_part","select_facing","trace_prop_edge","unwrap_prop",
                                      "draw_brush","paint_prop","verify_prop","export_glb"}:continue
        args=json.loads(json.dumps(e["arguments"]))
        for field in ("up","front","direction"):
            if field in args:args[field]=(rot@args[field]).tolist()
        for layer in args.get("layers",[]):
            if "grain" in layer:layer["grain"]=(rot@layer["grain"]).tolist()
        if key=="paint_prop":args["art"]=art_map.get(args["art"],args["art"])
        dump(params,args)
        result=cli("agent","call",dst,key,"--args",params,"--actor","controlled-pose-replay")
        assert result["ok"],result
        if key=="draw_brush":art_map[e["result"]["art"]]=result["result"]["art"]
    s=Session(dst);h=s.read();mesh=s.load_mesh(h);recs={k:v["value"] for k,v in mesh.records.items()}
    p=next(v for v in recs.values() if v.get("kind")=="prop-paint/1")
    src=next(r["value"] for r in source_mesh.records.values() if r["value"].get("kind")=="prop-paint/1")
    def xyz(m,rec):
        return np.array([np.asarray(seg[k])@m.xyz[m.triangles[seg["face"]]] for seg in rec["segments"] for k in ("a","b")])
    pa=xyz(source_mesh,source_mesh.records[src["course"]]["value"]);pd=xyz(mesh,recs[p["course"]])
    discrepancy=float(np.linalg.norm((pd-offset)@rot-pa,axis=1).max())
    assert src["artwork"]==p["artwork"] and discrepancy<.001
    report=delivered(folder,mesh,recs,h["events"],dict(np.load(OUT/"D/sealed/regions.npz")),rot)
    out={"sameArtworkBytes":True,"sameRepeatMm":src["style"]["repeat_mm"]==p["style"]["repeat_mm"],
         "sameNativeFaceAndVertexIds":np.array_equal(mesh.triangles,source_mesh.triangles),
         "maxPathDifferenceMmAfterInverseRigidTransform":discrepancy,"glb":report}
    dump(folder/"audit.json",out)
    return out


if __name__=="__main__":
    profiles();data=replay()
    print("Same artwork; maximum path discrepancy in mm",data["maxPathDifferenceMmAfterInverseRigidTransform"])
