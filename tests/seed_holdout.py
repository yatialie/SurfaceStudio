"""Blind production fixture from the official VRM sample; the rig is accessed only during scoring."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from surface import asset
from surface.model import triangle_mesh
from tests.rig_mesh import RigMesh


ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/"validation/v03-holdout"
SOURCE=FOLDER/"Seed-san.vrm"
BLOB="ff4223f9b42c8f22be35dcf23abe477d93101300"
FIXTURES={"seed":(SOURCE,BLOB,[1000,1000,-1000],[113,-77,49],72103,"VirtualCast, Inc."),
          "twist":(ROOT/"validation/v03-pixiv-holdout/Twist.vrm","8ee8717df1af676c4ab89c2344d5bcd907d039f9",
                   [-1000,1000,1000],[-92,41,67],29137,"(c) 2022 pixiv Inc.")}


def transform(x,fixture="seed"):
    # Deterministic rigid change of frame; the package and the model receive no axis labels.
    return np.asarray(x)[...,[2,1,0]]*FIXTURES[fixture][2]+FIXTURES[fixture][3]


def permutations(nv,nf,fixture="seed"):
    rng=np.random.default_rng(FIXTURES[fixture][4])
    return rng.permutation(nv),rng.permutation(nf)


def prepare(fixture="seed"):
    source,blob,*_=FIXTURES[fixture]
    raw=source.read_bytes()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==blob
    rig=RigMesh(source);p,t,_=rig.blocks()
    vp,fp=permutations(len(p),len(t),fixture)
    m=triangle_mesh(transform(p,fixture)[vp],np.argsort(vp)[t[fp]],unit="mm")
    asset.save(m,source.parent/"anonymous.surfasset")
    return {"vertices":len(p),"triangles":len(t),"sha256":hashlib.sha256(raw).hexdigest(),
            "credit":FIXTURES[fixture][-1],"gitBlob":blob}


def truth(m,fixture="seed"):
    from tests.agent_retest import RigTruth
    rig=RigMesh(FIXTURES[fixture][0])
    names=rig.doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
    ids=[names[k]["node"] for k in ("leftUpperArm","leftLowerArm","leftHand")]
    upper,lower,hand=ids
    descendants=rig.descendants(upper)
    groups={i:0 for i in descendants}
    groups.update({i:1 for i in rig.descendants(lower)})
    groups.update({i:2 for i in rig.descendants(hand)})
    p,t,weights,bones=rig.skin_reference(groups)
    vp,fp=permutations(len(p),len(t),fixture)
    np.testing.assert_array_equal(m.xyz,transform(p,fixture)[vp])
    np.testing.assert_array_equal(vp[m.triangles],t[fp])
    w=weights[vp][m.triangles].mean(axis=1)
    cls=w.argmax(axis=1);cls[w.sum(axis=1)==0]=-1
    return RigTruth(cls==0,(cls>=0)&(cls<=2),*[transform(bones[i],fixture) for i in ids],np.ptp(m.xyz[:,1]))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=["prepare"])
    p.add_argument("--fixture",choices=FIXTURES,default="seed")
    a=p.parse_args();print(json.dumps(prepare(a.fixture)))
