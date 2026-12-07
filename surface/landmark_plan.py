"""Explicit transfer of measured segment proportions, with an independently checkable drawing contract."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .agent_geometry import station_values
from .model import require
from .sections import direction


@lru_cache(maxsize=1)
def reference_rows():
    return json.loads(Path(__file__).with_name("arm_references.json").read_text(encoding="utf-8"))


def compare_arm(patch,shoulder,a):
    n=direction(a["axis"])
    g=a.get("guide")
    tip=np.asarray(a["tip"],dtype=float)
    require(tip.shape==(3,) and np.isfinite(tip).all(),"Tip must be a 3D hand-surface endpoint")
    anchors=station_values(np.vstack((shoulder["position"],tip)),n,g)
    s,t=map(float,anchors)
    us=float(shoulder["uncertainty"]);ut=float(a.get("tip_uncertainty",0))
    min_cov=float(a.get("minimum_coverage",.65))
    require(t-s>0 and us>=0 and ut>=0 and us+ut<t-s and 0<min_cov<=1,
            "Shoulder and fingertip intervals must be ordered along the declared axis/guide")
    corpus=reference_rows()
    predictions=[{"reference":row["reference"],"elbow":s+row["elbowFraction"]*(t-s),
                  "wrist":s+row["wristFraction"]*(t-s)} for row in corpus]

    def estimate(key):
        frac=np.array([r[key+"Fraction"] for r in corpus])
        mid=float(np.median(frac));mad=float(np.median(abs(frac-mid)))
        center=s+mid*(t-s)
        uncertainty=mad*(t-s)+(1-mid)*us+mid*ut
        full=[float(np.min((s-us)*(1-frac)+(t-ut)*frac)),float(np.max((s+us)*(1-frac)+(t+ut)*frac))]
        return dict(median=center,workingInterval=[center-uncertainty,center+uncertainty],allExamples=full)

    elbow,wrist=estimate("elbow"),estimate("wrist")
    policy=a.get("envelope","central")
    require(policy in ("central","all_examples"),"Choose central or all_examples")
    interval=elbow["workingInterval" if policy=="central" else "allExamples"]
    boundary=interval[0]
    values=station_values(patch.mesh.xyz,n,g)
    tri=values[patch.tri];low,high=tri.min(axis=1),tri.max(axis=1)
    crossing=(low<boundary)&(high>boundary)
    # The lower extent of a face touching the uncertain joint marks the beginning
    # of a possible mixed-skinning cell. This also works on irregular tessellations.
    strict=float(low[crossing].min()) if np.any(crossing) else boundary
    core_terminal=min(strict,boundary)
    need=min_cov*(elbow["median"]-s)
    start=s
    if core_terminal-start<need:
        start=max(s-us,core_terminal-need)
    end=core_terminal if core_terminal-start>=need-1e-8 else boundary
    if end-start<need:
        start=max(s-us,end-need)
    feasible=end-start>=need-1e-8
    cell=high-low
    near=(high>=start)&(low<=end)
    pitch=float(np.quantile(cell[near],.75)) if near.any() else 0.
    pad=max(.14*(end-start),.60*pitch)
    # Keep the support inside the surface extrema where possible. The solver will
    # validate actual connectivity and angular coverage before publishing anything.
    ext=values[patch.vertices]
    support=[max(float(ext.min()),start-pad),min(float(ext.max()),end+pad)]
    return {"kind":"arm-reference-plan/1","component":a["component"],"region":a.get("region"),
            "scopeSeed":int(patch.faces[0]),"axis":n.tolist(),"guide":g,"shoulder":a["shoulder"],
            "shoulderPosition":shoulder["position"],"shoulderUncertainty":us,"shoulderStation":s,
            "tipPosition":tip.tolist(),"tipStation":t,"tipUncertainty":ut,
            "references":predictions,"elbow":elbow,"wrist":wrist,"envelope":policy,
            "jointBoundary":boundary,"mixedCells":int(crossing.sum()),"coreTerminal":core_terminal,
            "minimumCoverage":min_cov,"minimumSpan":need,"maximumStart":s+us,"minimumStart":s-us,
            "recommendedLimits":[start,end],"recommendedSupport":support,"feasible":bool(feasible),
            "interpretation":"Reference scenarios, not measured anatomy or a population confidence interval. "
            "The substrate may be covered near the shoulder; exposure is separate from joint position."}


def check_contract(plan,limits):
    lo,hi=map(float,limits)
    violations=[]
    if not plan["minimumStart"]-1e-7<=lo<=plan["maximumStart"]+1e-7:violations.append("start_outside_shoulder_interval")
    if hi>plan["jointBoundary"]+1e-7:violations.append("end_inside_uncertain_elbow_interval")
    if hi-lo<plan["minimumSpan"]-1e-7:violations.append("insufficient_axial_coverage")
    return violations


def extent_options(plan,terminal_limit=None):
    """Rank candidate windows by length, subject to the model's declared contract."""
    lower=plan["minimumStart"]
    center=plan["shoulderStation"]
    far=plan["jointBoundary"] if terminal_limit is None else min(plan["jointBoundary"],terminal_limit)
    core=min(far,plan["coreTerminal"])
    options=set()
    for start in (lower,(lower+center)/2,center):
        for end in (*np.linspace(core,far,5),max(core,start+plan["minimumSpan"])):
            limits=(float(start),float(end))
            if end<=far+1e-8 and not check_contract(plan,limits):options.add(limits)
    return sorted(options,key=lambda p:(-(p[1]-p[0]),abs(p[0]-center)))


def classify_core(mesh,faces,plan):
    vertices,inverse=np.unique(mesh.triangles[faces].ravel(),return_inverse=True)
    h=station_values(mesh.xyz[vertices],plan["axis"],plan.get("guide"))
    return h[inverse.reshape(-1,3)].max(axis=1)<=plan["jointBoundary"]+1e-7
