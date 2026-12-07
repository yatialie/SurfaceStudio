import json
import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

source,points_file,out=map(Path,sys.argv[sys.argv.index("--")+1:])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(source.resolve()))
coords=[];triangles=[]
for o in bpy.context.scene.objects:
    if o.type!="MESH":continue
    m=o.data;m.calc_loop_triangles();base=len(coords)
    coords.extend(o.matrix_world@v.co for v in m.vertices)
    triangles.extend(tuple(base+i for i in f.vertices) for f in m.loop_triangles)
tree=BVHTree.FromPolygons(coords,triangles,all_triangles=True)
step=max(1e-6,1e-5*float(np.linalg.norm(np.ptp(np.asarray(coords),axis=0))))
count=96;angles=np.arange(count)*np.pi*(3-np.sqrt(5));z=1-2*(np.arange(count)+.5)/count;r=np.sqrt(1-z*z)
rays=np.vstack((np.c_[r*np.cos(angles),r*np.sin(angles),z],np.eye(3),-np.eye(3)))
points=np.load(points_file,allow_pickle=False);hits=np.zeros((len(points),len(rays)),bool)
for j,d0 in enumerate(rays):
    d=Vector(d0)
    for i,p in enumerate(points):
        hits[i,j]=tree.ray_cast(Vector(p)+d*step,d)[0] is None
stats={"blender":bpy.app.version_string,"physicalInkAreaSamples":len(points),"directions":len(rays),
       "originOffsetMetres":step,"visibleFromAnyTestedDirection":float(hits.any(axis=1).mean()),
       "bestSingleDirectionFraction":float(hits.mean(axis=0).max()),
       "method":"Stratified alpha and area-weighted texel centers; opaque double-sided geometry of the whole delivered model."}
out.write_text(json.dumps(stats,indent=2),encoding="utf-8")
