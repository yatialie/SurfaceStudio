"""Rebuild the independent arm-length reference table. No evaluated character is used here."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from surface.importers import read_fbx
from tests.kaykit_score import rig_reference
from tests.rig_mesh import RigMesh


def row(label,path,joints,hand_xyz,wrist_in_hand_frame):
    shoulder,elbow,wrist=map(np.asarray,joints)
    upper=float(np.linalg.norm(shoulder-elbow))
    fore=float(np.linalg.norm(elbow-wrist))
    hand=float(np.quantile(np.linalg.norm(hand_xyz-wrist_in_hand_frame,axis=1),.99))
    assert min(upper,fore,hand)>0 and len(hand_xyz)>=16
    total=upper+fore+hand
    return dict(reference=label,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                handVertices=len(hand_xyz),elbowFraction=round(upper/total,6),
                wristFraction=round((upper+fore)/total,6),
                segmentRatio=[round(x/total,6) for x in (upper,fore,hand)])


def measure(cesium,samba,robot):
    m=RigMesh(cesium); names=[n.get("name") for n in m.nodes]
    ids=[names.index("Skeleton_arm_joint_L__"+v+"_") for v in ("4","3","2")]
    xyz,_,w,bones=m.skin_reference(dict(zip(ids,range(3))))
    one=row("Cesium Man",cesium,[bones[i] for i in ids],xyz[w.argmax(axis=1)==2],bones[ids[2]])
    names,bs,ws=rig_reference(samba);full=read_fbx(samba)
    js=[bs["mixamorig:Left"+v] for v in ("Arm","ForeArm","Hand")]
    hand=np.array([name.startswith("mixamorig:LeftHand") for name in names])
    two=row("Samba Dancing",samba,js,full.xyz[ws[:,hand].sum(axis=1)>.5],js[2])
    m=RigMesh(robot); names=[n.get("name") for n in m.nodes]
    ids=[names.index(v) for v in ("UpperArm.L","LowerArm.L","Palm2.L")]
    hand=set()
    for n in ("Palm1.L","Palm2.L","Palm3.L","Thumb.L"):hand.update(m.descendants(names.index(n)))
    xyz,_,w,bones=m.skin_reference({n:0 for n in hand})
    three=row("RobotExpressive",robot,[m.world[n][:3,3] for n in ids],xyz[w[:,0]>.5],bones[ids[2]])
    return [one,two,three]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("cesium","samba","robot"):p.add_argument(name,type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    data=measure(a.cesium,a.samba,a.robot)
    if a.out:a.out.write_text(json.dumps(data,indent=2),encoding="utf-8")
    print(json.dumps(data))
