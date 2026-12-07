"""Independent, geometry-only test for the shipped Surface Studio. Run from the project root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from shapely import Point, Polygon

from surface import asset
from surface.model import triangle_mesh
from surface.queries import band
from surface.sections import section
from surface.topology import Patch


ROOT = Path(__file__).resolve().parents[1]
CASE = Path(os.environ.get("SURFACE_KAYKIT_TEST_DIR", ROOT / "validation" / "kaykit-mage"))
CLI = ROOT / "dist" / "SurfaceStudio" / "surf.exe"
GIT_BLOB = "78a42299871507d5322592fc02905e66dfb738ca"
SEED = 134198


def json_out(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def permutations(mesh):
    rng = np.random.default_rng(SEED)
    return (rng.permutation(len(mesh.xyz)), rng.permutation(len(mesh.triangles)),
            rng.permutation(len(mesh.data["edges"])))


def prep():
    if (CASE/"score.json").exists():
        raise RuntimeError("A scored trial exists; replay it or use a fresh SURFACE_KAYKIT_TEST_DIR")
    src = CASE/"Mage.fbx"
    raw = src.read_bytes()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() == GIT_BLOB
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"converted.surfasset"
        subprocess.run([CLI, "import", src, target], check=True, capture_output=True)
        full = asset.load(target)
    vp, fp, ep = permutations(full)
    inverse_v, inverse_e = np.argsort(vp), np.argsort(ep)
    edges = inverse_v[full.data["edges"][ep]]
    old = full.data["uses"][fp]
    uses = np.sign(old)*(inverse_e[np.abs(old)-1]+1)
    bare = triangle_mesh(full.xyz[vp], inverse_v[full.triangles[fp]], unit="mm", explicit=(edges, uses))
    assert bare.meta == {"unit":"mm", "groups":["surface"]}
    assert not len(bare.data["normals"]) and not len(bare.data["texcoords"]) and not bare.records
    asset.save(bare, CASE/"anonymous.surfasset")
    origin = {"repository":"KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0",
              "commit":"672074b73ba276876a19e8816ecdc5241817ab47",
              "path":"addons/kaykit_character_pack_adventures/Characters/fbx/Mage.fbx",
              "blob":GIT_BLOB, "bytes":len(raw), "sha256":hashlib.sha256(raw).hexdigest(),
              "vertices":len(bare.xyz), "triangles":len(bare.triangles)}
    json_out(CASE/"source.json",origin)
    return origin


def stock():
    template = ROOT/"dist"/"SurfaceStudio"/"examples"/"arm-band.surf"
    p = subprocess.run([CLI, "run", CASE/"anonymous.surfasset", template],
                       capture_output=True, encoding="utf-8",errors="replace")
    result = dict(exitCode=p.returncode, stdout=p.stdout.strip(), stderr=p.stderr.strip(),
                  templateSHA256=hashlib.sha256(template.read_bytes()).hexdigest())
    measure = template.read_text(encoding="utf-8").split("assert count(candidates)")[0] + "emit count(candidates)\n"
    counts = subprocess.run([CLI, "run", CASE/"anonymous.surfasset", "-"],input=measure,text=True,
                            capture_output=True,check=True)
    result["candidateCount"] = json.loads(counts.stdout)[0]
    json_out(CASE/"stock.json",result)
    return result


def overview():
    m = asset.load(CASE/"anonymous.surfasset")
    p = Patch(m)
    counts = np.bincount(p.parts[1])
    def brief(part):
        q = m.xyz[part.vertices]
        return [len(part.faces), np.round(q.min(axis=0)).tolist(),np.round(q.max(axis=0)).tolist()]
    return {"bounds":brief(p),"components":len(counts),
            "bySize":[[int(i),*brief(p.component(i))] for i in np.argsort(-counts)[:40]]}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ring_at(patch, x):
    cut = section(patch,[1,0,0],x)
    return [(c,np.array([s[0]["xyz"] for s in c.segments])) for c in cut.curves if c.closed]


def predict():
    """Diagnostic after the stock run. Axis and torso choice were inferred from anonymous queries."""
    target = CASE/"prediction.json"
    if (CASE/"score.json").exists():
        raise RuntimeError("The original prediction is locked; score or replay the saved program.")
    model = asset.load(CASE/"anonymous.surfasset")
    whole = Patch(model)
    # Paired transverse protrusions; opposite small supports extend toward +Z at ground level.
    arm_candidates = []
    for idx in range(whole.parts[0]):
        s = whole.component(idx)
        pts = model.xyz[s.vertices]
        dx,dy,dz = np.ptp(pts,axis=0)
        if pts[:,0].min()>0 and dx>2.8*max(dy,dz) and dx>0.25*np.ptp(model.xyz[:,1]):
            arm_candidates.append(idx)
    assert len(arm_candidates)==1
    arm = whole.component(arm_candidates[0])
    torso = whole.component(6)  # broad central component established by the blind overview
    xlo,xhi = np.quantile(model.xyz[arm.vertices,0],[0,1])
    length = xhi-xlo
    def profile(xs):
        result = []
        for x in xs:
            rings = ring_at(arm,float(x))
            if len(rings)==1:
                c,q = rings[0]
                result.append((float(x), c.length, q))
        return result
    # The proximal cap expands, then becomes a shaft. Estimate the joint before searching for exposed cloth.
    neck = profile(np.linspace(xlo+0.005*length,xlo+.30*length,75))
    plateau = float(np.median([row[1] for row in neck[-18:]]))
    root, _, cross = next(row for row in neck if row[1]>=.965*plateau)
    shoulder_center = (cross.min(axis=0)+cross.max(axis=0))/2
    shoulder = None
    for x,perim,pts in profile(np.arange(root,xlo+.45*length,2.0)):
        c = ring_at(arm,x)[0][0]
        i = int(pts[:,1].argmax())
        top = pts[i]
        cover = [Polygon(r[:,1:]) for _,r in ring_at(torso,x) if len(r)>=3]
        if not any(poly.is_valid and poly.covers(Point(top[1:])) for poly in cover):
            shoulder = dict(c.segments[i][0])
            break
    assert shoulder is not None
    elbow = min(profile(np.linspace(xlo+.36*length,xlo+.62*length,65)),key=lambda row: row[1])[0]
    cuff = profile(np.linspace(xlo+.65*length,xlo+.90*length,180))
    i = int(np.argmax([1-b[1]/a[1] for a,b in zip(cuff,cuff[1:])]))
    crease = (cuff[i][0]+cuff[i+1][0])/2
    # The constraints, including the geometry-discovered face address, are replayable in the released interpreter.
    ax = shoulder["xyz"][0]
    code = f"""surface 1
# Candidate from the anonymous geometry, +Y up and +Z toward the toes/face.
let arm = component(model,{arm_candidates[0]})
let span = extent(arm,[1,0,0])
record entireLimb = arm
record upperArm = band(arm,[1,0,0],span[0]-1,{elbow:.14f})
record shoulder = anchor(arm,{shoulder["face"]},{json.dumps(shoulder["weights"])})
record cuffCandidate = section(arm,[1,0,0],{crease:.14f})
let ribbon = band(arm,[1,0,0],{ax:.14f},{elbow:.14f})
record routeRegion = ribbon
let w = auto_spiral(ribbon,[1,0,0],[0,1,0],1)
emit w
if w.status == "ok"
    record winding = route(w)
    record localUV = chart(w)
end
"""
    program = CASE/"geometry-only.surf"
    program.write_text(code,encoding="utf-8")
    dest = CASE/"prediction.surfasset"
    proc = subprocess.run([CLI,"run",CASE/"anonymous.surfasset",program,"--save",dest],
                          check=True,capture_output=True,encoding="utf-8")
    outcome = json.loads(proc.stdout)[0]
    radius_profile = {str(round(row[0],1)):round(row[1],2) for row in (cuff[i],cuff[i+1])}
    fixed = dict(method="blind diagnostic using anonymous geometry, not an automatic anatomical classifier",
                 axis={"up":"+Y","front":"+Z","anatomicalLeft":"+X"},
                 leftLimbComponent=arm_candidates[0], torsoComponent=6, leftShoulderCenterMm=shoulder_center.tolist(),
                 exposedShoulderAnchor=shoulder, upperArmSpanMm=[float(xlo),elbow],cuffCandidateXmm=crease,
                 cuffPerimeterMm=radius_profile,
                 garmentVerdict="possible sleeve-to-hand transition; separate inner skin or cloth material unconfirmed",
                 routeSpanMm=[ax,elbow], route=outcome, anonymousSHA256=digest(CASE/"anonymous.surfasset"),
                 programSHA256=digest(program), predictedAssetSHA256=digest(dest))
    json_out(target,fixed)
    return fixed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step",choices=("prep","stock","overview","predict"))
    s = ap.parse_args().step
    print(json.dumps({"prep":prep,"stock":stock,"overview":overview,"predict":predict}[s](),ensure_ascii=True))
